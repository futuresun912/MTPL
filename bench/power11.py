"""Paired MMTPL graph powers with lag differences and projected steps. See power11.md."""
from argparse import ArgumentParser
from dataclasses import replace
from itertools import tee
from pathlib import Path

import numpy as np

from datasets import load
from fast_models import dot, fit, objective, parameters, queries, start
from half_pair import edge_ratios, split
from initializers import tangent_start
from power8 import NAMES, correct, first_edges
from power9 import RATE, STRENGTHS, WARM, river_start, settings
from power10 import RATES, SIZES, candidates, direction, refine
from river10 import KEYS, evaluate, guarded
from tune import save
from tune_large import stable_start

SEEDS = range(1160270, 1160290)
POWERS = (1., .5)
POLICIES = ('independent', 'joint')
LARGE = (800, 1200, 1800)


def seeds(n):
    return SEEDS[:10] if n in LARGE else SEEDS


def modes(name):
    return ('v10', 'v11', 'path') if name == 'SARCOS' else ('v10', 'v11')


def differences(g, p):
    """Change the ridge penalty through a basis of consecutive gauge differences."""
    x, y = g.xs[0], np.column_stack(g.ys)
    if g.d != 8*g.T+1:
        raise ValueError('Expected eight RF1 gauge blocks and intercept')
    basis = np.eye(g.d)
    basis[-1, -1] = 10.
    for i in range(1, 8):
        rows = slice(i*g.T, (i+1)*g.T)
        basis[rows, rows] *= 2.*.5**(i-1)
        basis[rows, slice((i-1)*g.T, i*g.T)] = -basis[rows, rows]
    prior = np.zeros((g.d, g.T))
    prior[:g.T] = np.diag(y.std(axis=0))
    z = x@basis.T
    w = prior+basis.T@np.linalg.solve(z.T@z+p.ridge*np.eye(g.d), z.T@(y-x@prior))
    a, b = start(g, p, initial_slopes=w.T)
    stable_start(x, g.ys, first_edges(g), p, a, b[:g.T]*a, b[g.T:].reshape(g.T, len(x), g.d))
    return a, b


def projected(g, a, b, distances, smooth):
    """Take a normalized graph step orthogonal to each local training design."""
    mat, degree = g.laplacian(distances, 1., smooth)
    raw = -(mat@b)[g.T:]/np.maximum(degree[g.T:, None], 1e-15)
    z = g.x*a[g.task]
    return (3/16)*(raw-z*(dot(z, raw)/np.maximum(dot(z, z), 1e-15))[:, None])


def profiles(g, name, index):
    n = len(g.xs[0])
    kind, p, width, reg = list(settings(name, n))[index]
    if name == 'SARCOS':
        pair = correct(g, tangent_start(g, p, width, reg)[0])
        yield kind, p, pair, ('v10', 'v11', 'path')
    elif index == int(n >= 256):
        yield kind, p, river_start(g, p, kind == 'lag'), ('v10',)
        p = replace(p, ridge=n*(.025 if n < 256 else .125))
        yield 'diff', p, differences(g, p), ('v11',)
    else:
        # Keep the lag prior when scarce, the ridge prior for larger folds.
        yield kind, p, river_start(g, p, kind == 'lag'), ('v10', 'v11')


def select(g, val, truth, means, name):
    """Select the first validation minimum, independently and by paired mean."""
    q = queries(g, val)
    energy = g.y@g.y
    graphs = g, g.with_power(.5)
    local = g.i >= g.T
    trials, fits, starts = {}, {}, {}
    for index in range(2):
        for kind, base, (a, b), arms in profiles(g, name, index):
            theta = parameters(g, a, b)
            raw = evaluate(theta, q, means, truth)
            for mode in arms:
                starts[mode, index] = theta
            dist = g.dist(b)
            d = direction(g, a, b, name)
            if name == 'RF1':
                d = guarded(g, d)[0]
            # Compute the shared proposal and its distances lazily. Each
            # strength and power still evaluates its own exact objective.
            common = iter(tee(candidates(g, b, d), len(graphs)*len(STRENGTHS)))
            for graph in graphs:
                norm = graph.fusion_norm(dist)
                if min(energy, norm) <= 0:
                    raise ValueError('Nonpositive task or graph energy')
                if name == 'SARCOS':
                    proj = projected(graph, a, b, dist, base.smooth)
                    moves = iter(tee(candidates(g, b, proj), len(STRENGTHS)))
                for j, strength in enumerate(STRENGTHS):
                    p = replace(base, fusion=strength*energy/norm, outer=3)
                    initial = objective(graph, a, b, p, dist=dist)[0]
                    shared = {}
                    for mode in arms:
                        op = 'path' if mode == 'path' else (
                            'project' if mode == 'v11' and name == 'SARCOS' else 'anchor')
                        if op not in shared:
                            if op == 'path':
                                info = {}
                                pred, h = fit(graph, replace(p, outer=4-WARM[op]),
                                              initial_pair=(a, b), rate=RATE, warm_steps=WARM[op],
                                              warm_fraction=.25, diagnostics=info, keep_distances=True)
                                shared[op] = pred, h, info['edge_distances'], 0.
                            else:
                                options = next(moves if op == 'project' else common)
                                shared[op] = refine(graph, p, (a, b), initial, options, RATES[name])
                            cost = evaluate(shared[op][0], q, means, truth)
                            shared[op] += (cost,)
                        pred, h, final, alpha, cost = shared[op]
                        if h[0] != initial or not np.isfinite(h).all() or np.any(np.diff(h) > 0):
                            raise ArithmeticError('Invalid target trajectory')
                        trial = 2*index+j
                        key = mode, trial, graph.p
                        fits[key] = pred
                        trials[key] = dict(mode=mode, trial=trial, p=graph.p, init=kind,
                            ridge=p.ridge, local=p.local, energy=energy, norm=norm,
                            fusion=p.fusion, strength=strength, step=alpha,
                            history=' '.join(map(str, h.tolist())),
                            **{'val_'+k: cost[k] for k in KEYS},
                            **{'raw_'+k: raw[k] for k in KEYS},
                            **edge_ratios(dist[local], final[local]))
    chosen, best = {}, {}
    for mode in modes(name):
        best[mode] = int(np.argmin([trials[mode, i, 1.]['raw_rmse'] for i in (0, 2)]))
        error = np.array([[trials[mode, j, p]['val_rmse'] for p in POWERS] for j in range(4)])
        shared = int(error.mean(axis=1).argmin())
        for k, power in enumerate(POWERS):
            chosen[mode, 'independent', power] = int(error[:, k].argmin())
            chosen[mode, 'joint', power] = shared
    return trials, fits, starts, chosen, best


def run(x, y, name, n, seed):
    g, val, truth, test, targets, means = split(x, y, name, seed, n)
    trials, fits, starts, chosen, best = select(g, val, truth, means, name)
    q = queries(g, test)
    meta = dict(dataset=name, ntrain=n, seed=seed)
    raw = {k: evaluate(theta, q, means, targets) for k, theta in starts.items()}
    scores, rows = {}, []
    for (mode, policy, power), i in chosen.items():
        key = mode, i, power
        if key not in scores:
            scores[key] = evaluate(fits[key], q, means, targets)
        rows.append(dict(**meta, **trials[key], policy=policy, **scores[key], best=best[mode],
                         **{'start_'+k: raw[mode, best[mode]][k] for k in KEYS},
                         **{'own_'+k: raw[mode, i//2][k] for k in KEYS}))
    return rows, [dict(**meta, **t) for t in trials.values()]


def data(name, cache):
    xs, ys = load('SARCOS_full' if name == 'SARCOS' else name, cache)
    if not all(np.array_equal(xs[0], x) for x in xs):
        raise ValueError('Expected shared designs')
    return xs[0], np.column_stack(ys)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('name', choices=NAMES)
    parser.add_argument('--sizes', type=int, choices=SIZES+LARGE, nargs='+', default=SIZES)
    parser.add_argument('--out', type=Path, default=Path('results/power/v11'))
    parser.add_argument('--cache', default='.cache')
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    x, y = data(args.name, args.cache)
    for n in args.sizes:
        stem = f'{args.name}_{n}'
        tests, trials = args.out/(stem+'.csv'), args.out/(stem+'_trials.csv')
        if tests.exists() or trials.exists():
            raise FileExistsError('Use fresh paths')
        rows, trace = [], []
        for seed in seeds(n):
            a, b = run(x, y, args.name, n, seed)
            rows.extend(a)
            trace.extend(b)
            print(args.name, n, seed, flush=True)
        save(tests, rows)
        save(trials, trace)
