"""Paired PR Table 4 study with common validation budgets for both powers.

Run python bench/half_pair.py SARCOS and python bench/half_pair.py RF1.
See HALF_PAIR.md for the protocol, limitations and interpretation.
"""
import argparse
import csv
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import numpy as np

from datasets import load
from fast_models import (Graph, Params, fit, metrics, native_predict, parameters,
                         queries, start)
from initializers import tangent_start
from large import robust_inputs
from tune_large import stable_start


def split(x, y, name, seed, n):
    """Shared, nested training samples, fixed validation/test rows per seed."""
    if not 7 <= n <= len(x)-400:
        raise ValueError('Need at least 7 training and 400 held-out rows')
    order = np.random.default_rng(seed).permutation(len(x))
    test, valid, train = order[:200], order[200:400], order[400:400+n]
    return prepare(x, y, name, train, valid, test)


def prepare(x, y, name, train, valid, test):
    """Apply the shared training-only transforms to preassigned row indices."""
    indices = np.concatenate((train, valid, test))
    if (not np.issubdtype(indices.dtype, np.integer) or indices.ndim != 1 or
            len(train) < 7 or not len(valid) or not len(test) or len(x) != len(y) or
            np.any((indices < 0) | (indices >= len(x))) or len(np.unique(indices)) != len(indices)):
        raise ValueError('Need disjoint nonempty row sets and at least seven training rows')
    mu, sd = x[train].mean(0), x[train].std(0)
    sd[sd < 1e-10] = 1.
    groups = [[np.column_stack(((x[idx]-mu)/sd, np.ones(len(idx))))]*y.shape[1]
              for idx in (train, valid, test)]
    if name == 'RF1':
        groups = robust_inputs(groups)
    means = y[train].mean(0)
    graph = Graph(groups[0], list((y[train]-means).T), 'MMTPL')
    return graph, groups[1], list(y[valid].T), groups[2], list(y[test].T), means


def templates(g, name):
    """Two shared initializers in the original feature dimension."""
    rf = name == 'RF1'
    n = len(g.xs[0])
    p = Params(4. if rf else .25, 0, .75 if rf else .8, .25, 1/16, 1/64,
               inner=2, outer=4, smooth=.05)
    a, f = start(g, p)
    # All outputs share a training design. Reuse the first task's graph.
    mask = (g.i >= g.T) & (g.i < g.T+n)
    edges = g.i[mask]-g.T, g.j[mask]-g.T, g.w[mask]
    stable_start(g.xs[0], g.ys, edges, p, a, f[:g.T]*a, f[g.T:].reshape(g.T,n,g.d))
    yield 'stable', p, (a, f), 0., 0.
    p = replace(p, ridge=.25, local=1.)
    width, reg = (.5 if rf else 4.), .01
    pair, _ = tangent_start(g, p, width, reg)
    yield 'tangent', p, pair, width, reg


def score(theta, query, means, truth):
    pred = native_predict(theta, query).reshape(len(means), -1) + means[:, None]
    rmse = metrics(truth, pred.ravel())['rmse']
    if not np.isfinite(rmse):
        raise ArithmeticError('Non-finite RMSE')
    return rmse


def edge_ratios(initial, final):
    """Contracted fractions by initial local edge length, excluding zero ties."""
    positive = initial > 0
    if not positive.any():
        return dict(short_ratio=None, long_ratio=None)
    lo, hi = np.quantile(initial[positive], [.25, .75])
    def ratio(mask):
        return final[mask].sum()/initial[mask].sum()
    return dict(short_ratio=ratio(positive & (initial <= lo)), long_ratio=ratio(initial >= hi))


def select(g, x_valid, y_valid, means, name, outer=4, inner=2, edges=False):
    """Independent validation minima and a common-profile sensitivity check."""
    query = queries(g, x_valid)
    half = g.with_power(.5)
    trials, fits, starts = [], [], []
    for kind, base, pair, width, reg in templates(g, name):
        # Match the exact graph penalty at the identical initial coefficients.
        d = g.dist(pair[1])
        local_edges = d[g.i >= g.T]
        size = half.fusion_norm(d)
        scale = g.fusion_norm(d)/size if size > 0 else 1/(2*len(d))
        initial = parameters(g, *pair)
        for strength in (1/16, 1.):
            trial = len(fits)
            starts.append(initial)
            models = []
            for graph, ratio in ((g, 1.), (half, scale)):
                p = replace(base, fusion=strength*ratio, outer=outer, inner=inner)
                info = {} if edges else None
                tic = perf_counter()
                theta, h = fit(graph, p, initial_pair=pair, diagnostics=info, keep_distances=edges)
                duration = perf_counter()-tic
                if np.any(np.diff(h) > 0) or not np.isfinite(h).all():
                    raise ArithmeticError('Objective must be finite and nonincreasing')
                validation = score(theta, query, means, y_valid)
                trials.append(dict(trial=trial, p=graph.p, init=kind, width=width, reg=reg,
                                   strength=strength, fusion=p.fusion, factor=p.factor, l1=p.l1,
                                   ridge=p.ridge, local=p.local, outer=p.outer, inner=p.inner,
                                   smooth=p.smooth, steps=len(h)-1, fit_s=duration, initial=h[0],
                                   final=h[-1], start_median_edge=np.median(local_edges),
                                   start_mean_edge=local_edges.mean(), val_rmse=validation))
                if edges:
                    final = info['edge_distances'][g.i >= g.T]
                    trials[-1].update(edge_ratios(local_edges, final))
                models.append(theta)
            np.testing.assert_allclose(trials[-1]['initial'], trials[-2]['initial'], rtol=1e-10)
            fits.append(models)
    scores = np.array([r['val_rmse'] for r in trials]).reshape(-1, 2)
    joint = scores.mean(1).argmin()
    chosen = dict(independent=scores.argmin(0), joint=(joint, joint))
    return trials, fits, starts, chosen


def run(x, y, name, seed, n, outer=4, inner=2, edges=False):
    g, val, truth, test, targets, means = split(x, y, name, seed, n)
    trials, fits, starts, chosen = select(g, val, truth, means, name, outer, inner, edges)
    info = dict(dataset=name, seed=seed, ntrain=n, nval=200, ntest=200)
    query = queries(g, test)
    results, errors, baseline = [], {}, {}
    for policy, choices in chosen.items():
        for k, j in enumerate(choices):
            trial = trials[2*j+k]
            if (j,k) not in errors:
                errors[j,k] = score(fits[j][k], query, means, targets)
            if trial['init'] not in baseline:
                baseline[trial['init']] = score(starts[j], query, means, targets)
            results.append(dict(**info, policy=policy, **trial, test_rmse=errors[j,k],
                                start_rmse=baseline[trial['init']]))
    return results, [dict(**info, **r) for r in trials]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('name', choices=('SARCOS', 'RF1'))
    ap.add_argument('--cache', default='.cache')
    ap.add_argument('--out', type=Path, default=Path('results/half'))
    ap.add_argument('--seed', type=int, default=100270)
    ap.add_argument('--repeats', type=int, default=10)
    ap.add_argument('--sizes', nargs='+', type=int, default=[100, 200, 300, 500, 800, 1200, 1800])
    ap.add_argument('--outer', type=int, default=4)
    ap.add_argument('--inner', type=int, default=2)
    ap.add_argument('--edges', action='store_true', help='Measure shrinkage of short and long edges')
    a = ap.parse_args()
    if min(a.outer, a.inner) < 1:
        ap.error('Positive iteration limits required')
    if a.repeats <= 0 or a.seed < 0 or len(set(a.sizes)) != len(a.sizes):
        ap.error('Need positive repeats, nonnegative seed and unique sizes')
    xs, ys = load('SARCOS_full' if a.name == 'SARCOS' else a.name, a.cache)
    x, y = xs[0], np.column_stack(ys)
    if not all(np.array_equal(x, other) for other in xs):
        raise ValueError('Expected common designs')
    del xs
    a.out.mkdir(parents=True, exist_ok=True)
    path = a.out / f'{a.name}_{a.seed}.csv'
    trace = path.with_name(path.stem+'_trials.csv')
    if path.exists() or trace.exists():
        ap.error('Choose a fresh output folder')
    with path.open('x', newline='') as summary, trace.open('x', newline='') as log:
        for n in a.sizes:
            for seed in range(a.seed, a.seed+a.repeats):
                rows, trials = run(x, y, a.name, seed, n, a.outer, a.inner, a.edges)
                if seed == a.seed and n == a.sizes[0]:
                    result = csv.DictWriter(summary, fieldnames=rows[0])
                    history = csv.DictWriter(log, fieldnames=trials[0])
                    result.writeheader()
                    history.writeheader()
                result.writerows(rows)
                history.writerows(trials)
                summary.flush()
                log.flush()
                print(a.name, seed, n, [r['test_rmse'] for r in rows[:2]], flush=True)


if __name__ == '__main__':
    main()
