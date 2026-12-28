"""Equal-budget, matched-fusion MMTPL continuation. See power9.md."""
import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np

import power5
import power8
from audit_half import POWERS
from datasets import load
from fast_models import Params, fit, parameters, queries, start
from half_pair import edge_ratios, score, split
from initializers import tangent_start
from power5 import SIZES, STRENGTHS
from power5_audit import save
from power8 import NAMES, correct, first_edges
from tune_large import stable_start

SEEDS = range(930270, 930280)
WARM = {'direct': 0, 'path': 2}
RATE = .125
BASE = Params(.25, 0., 1., .25, 1/64, 1/64, inner=2, outer=4, smooth=.05)


def settings(name, n):
    if name == 'RF1':
        yield 'ridge', replace(BASE, ridge=.1*n), 0., 0.
        yield 'lag', replace(BASE, ridge=.05*n*(n/100)**.5, local=n/(n+40)), 0., 0.
    elif name == 'SARCOS':
        for width, reg in ((4., .01), (8., .005)):
            yield 'corrected', BASE, width, reg
    else:
        raise ValueError(name)


def river_start(g, p, lag):
    """Shrink older lag coefficients more than the current gauge block."""
    x, y = g.xs[0], np.column_stack(g.ys)
    if g.d != 8*g.T+1:
        raise ValueError('Expected eight RF1 gauge blocks and a bias')
    penalty = p.ridge*np.eye(g.d)
    penalty[-1, -1] *= .01
    prior = np.zeros((g.d, g.T))
    if lag:
        penalty[:g.T, :g.T] *= .1
        prior[:g.T] = np.diag(y.std(axis=0))
    slopes = np.linalg.solve(x.T@x+penalty, x.T@y+penalty@prior)
    a, f = start(g, p, initial_slopes=slopes.T)
    stable_start(x, g.ys, first_edges(g), p, a, f[:g.T]*a,
                 f[g.T:].reshape(g.T, len(x), g.d))
    return a, f


def select(g, val, truth, means, name):
    """Set all decisions before test features or responses are available."""
    q = queries(g, val)
    graphs = (g, g.with_power(.5))
    trials, fits, raw, costs = {}, {}, [], []
    for index, (kind, base, width, reg) in enumerate(settings(name, len(g.xs[0]))):
        pair = (river_start(g, base, kind == 'lag') if name == 'RF1' else
                correct(g, tangent_start(g, base, width, reg)[0]))
        raw.append(parameters(g, *pair))
        costs.append(score(raw[-1], q, means, truth))
        dist = g.dist(pair[1])
        local = g.i >= g.T
        lengths = dist[local]
        norms = [graph.fusion_norm(dist) for graph in graphs]
        energy = g.y@g.y
        if min(*norms, energy) <= 0:
            raise ValueError('Matching needs positive response and fusion energy')
        for j, fraction in enumerate(STRENGTHS):
            idx = 2*index+j
            for graph, norm in zip(graphs, norms, strict=True):
                for mode, warm in WARM.items():
                    p = replace(base, fusion=fraction*energy/norm, outer=4-warm)
                    info = {}
                    theta, h = fit(graph, p, rate=RATE, initial_pair=pair, warm_steps=warm,
                                   warm_fraction=.25, diagnostics=info, keep_distances=True)
                    if not np.isfinite(h).all() or np.any(np.diff(h) > 0):
                        raise ArithmeticError('Invalid target objective history')
                    key = mode, idx, graph.p
                    fits[key] = theta
                    ratios = edge_ratios(lengths, info['edge_distances'][local])
                    trials[key] = dict(mode=mode, trial=idx, profile=index, p=graph.p,
                        init=kind, width=width, reg=reg, ridge=p.ridge, local=p.local,
                        strength=fraction, energy=energy, norm=norm, fusion=p.fusion,
                        factor=p.factor, l1=p.l1, rate=RATE, inner=p.inner, outer=p.outer,
                        smooth=p.smooth, warm=warm, warm_best=info['warm_best_step'],
                        target_steps=info['target_steps'], steps=len(h)-1,
                        start_median_edge=np.median(lengths), start_mean_edge=lengths.mean(),
                        initial=h[0], final=h[-1], history=' '.join(map(str, h.tolist())),
                        val_start=costs[-1], val_rmse=score(theta, q, means, truth), **ratios)
    chosen = {}
    for mode in WARM:
        errors = np.array([[trials[mode,j,p]['val_rmse'] for p in POWERS] for j in range(4)])
        shared = errors.mean(1).argmin()
        for k, power in enumerate(POWERS):
            chosen[mode,'independent',power] = errors[:, k].argmin()
            chosen[mode,'joint',power] = shared
    return trials, fits, raw, chosen, np.argmin(costs)


def run(x, y, name, seed, n):
    g, val, truth, test, targets, means = split(x, y, name, seed, n)
    trials, fits, raw, chosen, best = select(g, val, truth, means, name)
    q = queries(g, test)
    meta = dict(dataset=name, seed=seed, ntrain=n, nval=200, ntest=200)
    controls = [score(theta, q, means, targets) for theta in raw]
    rows, errors = [], {}
    for (mode, policy, power), idx in chosen.items():
        key = mode, idx, power
        if key not in errors:
            errors[key] = score(fits[key], q, means, targets)
        t = trials[key]
        rows.append(dict(**meta, policy=policy, **t, test_rmse=errors[key],
                         start_rmse=controls[t['profile']], selected_start=best,
                         selected_start_rmse=controls[best]))
    return rows, [dict(**meta, **r) for r in trials.values()]


RUNNERS = {'v5': power5.run, 'v8': power8.run, 'v9': run}


def study(folder, cache, name, versions):
    folder.mkdir(exist_ok=True, parents=True)
    xs, ys = load('SARCOS_full' if name == 'SARCOS' else name, cache)
    if not all(np.array_equal(xs[0], x) for x in xs):
        raise ValueError('Expected shared designs')
    x, y = xs[0], np.column_stack(ys)
    for label in versions:
        main, trace = folder/f'{name}_{label}.csv', folder/f'{name}_{label}_trials.csv'
        if main.exists() or trace.exists():
            raise FileExistsError('Choose fresh output paths')
        rows, logs = [], []
        for n in SIZES:
            for seed in SEEDS:
                results, trials = RUNNERS[label](x, y, name, seed, n)
                rows.extend(results)
                logs.extend(trials)
                print(name, label, n, seed, flush=True)
        save(main, rows)
        save(trace, logs)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('name', choices=NAMES)
    parser.add_argument('--out', type=Path, default=Path('results/power/v9'))
    parser.add_argument('--cache', default='.cache')
    parser.add_argument('--versions', choices=RUNNERS, nargs='+', default=list(RUNNERS))
    args = parser.parse_args()
    study(args.out, args.cache, args.name, args.versions)
