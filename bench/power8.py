"""Compare two exponent-matched starts at a fixed optimization budget.

Use power5.py as a separate reference on the same splits. See power8.md.
"""
import argparse
import csv
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix

from audit_half import POWERS
from balance_check import balance
from datasets import load
from fast_models import fit, parameters, queries, start
from half_pair import score, split
from power5 import RATE, SIZES, STRENGTHS, profiles
from tune_large import stable_start

SEEDS = range(820270, 820280)
NAMES = ('SARCOS', 'RF1')
MODES = ('secant', 'balanced')


def first_edges(g):
    """Use the first training graph for all outputs of a shared design."""
    if not g.equal or not all(x is g.xs[0] for x in g.xs):
        raise ValueError('Expected shared training designs')
    mask = (g.i >= g.T) & (g.i < g.T+len(g.xs[0]))
    return g.i[mask]-g.T, g.j[mask]-g.T, g.w[mask]


def correct(g, pair):
    """Fit one local slope adjustment to training secants per center.

    Keep the original predictions at the centers. Group by neighborhood
    size to share one batched solve across vertices and all outputs.
    """
    a, f = pair
    if g.method != 'MMTPL' or np.any(a == 0):
        raise ValueError('Expected nonzero tangent factors')
    x, y = g.xs[0], np.stack(g.ys, axis=1)
    n = len(x)
    i, j, w = first_edges(g)
    graph = csr_matrix((w, (i, j)), shape=(n, n))
    graph = graph+graph.T
    degree = np.diff(graph.indptr)
    theta = parameters(g, a, f).reshape(g.T, n, g.d).transpose(1, 2, 0)
    out = f.copy()
    local = out[g.T:].reshape(g.T, n, g.d)
    for k in np.unique(degree[degree > 0]):
        ids = np.flatnonzero(degree == k)
        nbr = graph.indices[graph.indptr[ids, None]+np.arange(k)]
        dx = x[nbr, :-1]-x[ids, None, :-1]
        res = y[nbr]-y[ids, None]-dx@theta[ids, :-1]
        tr = dx.transpose(0, 2, 1)
        dual = k < g.d-1
        gram = dx@tr if dual else tr@dx
        ridge = np.trace(gram, axis1=1, axis2=2)/k+1e-6
        diag = np.arange(gram.shape[1])
        gram[:, diag, diag] += ridge[:, None]
        delta = np.linalg.solve(gram, res if dual else tr@res)
        if dual:
            delta = tr@delta
        local[:, ids, :-1] += delta.transpose(2, 0, 1)/a[:, None, :-1]
        local[:, ids, -1] -= np.einsum('nd,ndt->tn', x[ids, :-1], delta)/a[:, None, -1]
    return a, out


def starts(g, name):
    if name == 'SARCOS':
        for _, p, pair, width, reg in profiles(g, name):
            yield 'corrected', p, correct(g, pair), width, reg
    elif name == 'RF1':
        # Keep one generic baseline. Center the second ridge on the same
        # gauge's current level in standardized units, using train SDs only.
        old = next(profiles(g, name))
        yield old
        x, y = g.xs[0], np.stack(g.ys, axis=1)
        if x.shape[1]-1 < g.T:
            raise ValueError('Need a current reading per target')
        p = replace(old[1], ridge=.04*len(x), local=.5)
        prior = np.zeros((g.d, g.T))
        prior[:g.T] = np.diag(y.std(axis=0))
        penalty = p.ridge*np.eye(g.d)
        penalty[-1, -1] *= .01
        slopes = np.linalg.solve(x.T@x+penalty, x.T@y+penalty@prior)
        a, f = start(g, p, initial_slopes=slopes.T)
        stable_start(x, g.ys, first_edges(g), p, a, f[:g.T]*a, f[g.T:].reshape(g.T, len(x), g.d))
        yield 'persistence', p, (a, f), 0., 0.
    else:
        raise ValueError(name)


def select(g, val, truth, means, name):
    """Finish independent and shared selections before test queries exist."""
    q = queries(g, val)
    graphs = (g, g.with_power(.5))
    trials, models, raw, costs = {}, {}, [], []
    for index, (kind, base, pair, width, reg) in enumerate(starts(g, name)):
        raw.append(parameters(g, *pair))
        costs.append(score(raw[-1], q, means, truth))
        dist = g.dist(pair[1])
        norm = graphs[1].fusion_norm(dist)
        ratio = g.fusion_norm(dist)/norm if norm > 0 else 1/(2*len(dist))
        lengths = dist[g.i >= g.T]
        for j, strength in enumerate(STRENGTHS):
            idx = 2*index+j
            params = replace(base, fusion=strength)
            scaled, scale = balance(g, params, pair, 'full')
            for mode, init, c in zip(MODES, (pair, scaled), (1., scale), strict=True):
                for graph, multiplier in zip(graphs, (1., ratio), strict=True):
                    p = replace(params, fusion=strength*multiplier)
                    theta, h = fit(graph, p, initial_pair=init, rate=RATE)
                    if not np.isfinite(h).all() or np.any(np.diff(h) > 0):
                        raise ArithmeticError('Invalid objective trajectory')
                    key = mode, idx, graph.p
                    models[key] = theta
                    trials[key] = dict(mode=mode, trial=idx, profile=index, p=graph.p,
                        init=kind, width=width, reg=reg, ridge=p.ridge, local=p.local,
                        strength=strength, fusion=p.fusion, factor=p.factor, l1=p.l1,
                        rate=RATE, scale=c, inner=p.inner, outer=p.outer, smooth=p.smooth,
                        start_median_edge=np.median(lengths)/c, start_mean_edge=lengths.mean()/c,
                        initial=h[0], final=h[-1], steps=len(h)-1,
                        history=' '.join(map(str, h.tolist())), val_start=costs[-1],
                        val_rmse=score(theta, q, means, truth))
    chosen = {}
    for mode in MODES:
        errors = np.array([[trials[mode,j,p]['val_rmse'] for p in POWERS] for j in range(4)])
        shared = errors.mean(1).argmin()
        for k, power in enumerate(POWERS):
            chosen[mode,'independent',power] = errors[:, k].argmin()
            chosen[mode,'joint',power] = shared
    return trials, models, raw, chosen, np.argmin(costs)


def run(x, y, name, seed, n):
    g, val, truth, test, targets, means = split(x, y, name, seed, n)
    trials, models, raw, chosen, best = select(g, val, truth, means, name)
    q = queries(g, test)
    meta = dict(dataset=name, seed=seed, ntrain=n, nval=200, ntest=200)
    controls = [score(theta, q, means, targets) for theta in raw]
    rows, errors = [], {}
    for (mode, policy, power), j in chosen.items():
        fixed = chosen[MODES[0],policy,power]
        for idx in (j, fixed):
            key = mode, idx, power
            if key not in errors:
                errors[key] = score(models[key], q, means, targets)
        t = trials[mode,j,power]
        rows.append(dict(**meta, policy=policy, **t, test_rmse=errors[mode,j,power],
                         fixed_trial=fixed, fixed_rmse=errors[mode,fixed,power],
                         start_rmse=controls[t['profile']], selected_start=best,
                         selected_start_rmse=controls[best]))
    return rows, [dict(**meta, **r) for r in trials.values()]


def study(folder, cache, name):
    folder.mkdir(exist_ok=True, parents=True)
    path, trace = folder/f'{name}.csv', folder/f'{name}_trials.csv'
    if path.exists() or trace.exists():
        raise FileExistsError('Use an unused output path')
    xs, ys = load('SARCOS_full' if name == 'SARCOS' else name, cache)
    if not all(np.array_equal(xs[0], x) for x in xs):
        raise ValueError('Expected shared design')
    x, y = xs[0], np.column_stack(ys)
    del xs
    with path.open('x', newline='') as dest, trace.open('x', newline='') as log:
        for n in SIZES:
            for seed in SEEDS:
                rows, trials = run(x, y, name, seed, n)
                if n == SIZES[0] and seed == SEEDS.start:
                    writer = csv.DictWriter(dest, fieldnames=rows[0])
                    logger = csv.DictWriter(log, fieldnames=trials[0])
                    writer.writeheader()
                    logger.writeheader()
                writer.writerows(rows)
                logger.writerows(trials)
                dest.flush()
                log.flush()
                print(name, seed, n, 'complete', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('name', choices=NAMES)
    parser.add_argument('--out', type=Path, default=Path('results/power/v8'))
    parser.add_argument('--cache', default='.cache')
    args = parser.parse_args()
    study(args.out, args.cache, args.name)
