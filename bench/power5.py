"""Matched small-sample MMTPL fits with a validation-selected start-only control.

See power5.md for reproduction and limitations. The exponent affects only
the fusion penalty. The starting coefficients are shared by both powers.
"""
import argparse
import csv
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import numpy as np

from datasets import load
from fast_models import Params, fit, parameters, queries, start
from half_pair import edge_ratios, score, split
from initializers import tangent_start
from tune_large import stable_start

SIZES = (100, 200, 300, 500)
STRENGTHS = (1/64, 1/4)
RATE = .25


def profiles(g, name):
    """Four candidates per power come from two starts and two penalties."""
    n = len(g.xs[0])
    base = Params(.25, 0., 1., .25, 1/64, 1/64, inner=2, outer=4, smooth=.05)
    if name == 'SARCOS':
        for width, reg in ((4., .01), (8., .005)):
            pair, _ = tangent_start(g, base, width, reg)
            yield 'tangent', base, pair, width, reg
    elif name == 'RF1':
        # The tasks share the training design and the secant neighborhoods.
        mask = (g.i >= g.T) & (g.i < g.T+n)
        edges = g.i[mask]-g.T, g.j[mask]-g.T, g.w[mask]
        for ridge, local in (((n/100)**2, n/(n+30)), (4*(n/100)**2, 1.)):
            p = replace(base, ridge=ridge, local=local)
            a, f = start(g, p)
            stable_start(g.xs[0], g.ys, edges, p, a, f[:g.T]*a, f[g.T:].reshape(g.T,n,g.d))
            yield 'stable', p, (a, f), 0., 0.
    else:
        raise ValueError('Expected RF1 or SARCOS')


def select(g, val, truth, means, name):
    """Choose two independent fits, a shared profile and a separate raw start."""
    q = queries(g, val)
    half = g.with_power(.5)
    starts, costs, models, trials = [], [], [], []
    for index, (kind, base, pair, width, reg) in enumerate(profiles(g, name)):
        initial = parameters(g, *pair)
        starts.append(initial)
        costs.append(score(initial, q, means, truth))
        dist = g.dist(pair[1])
        local = g.i >= g.T
        lengths = dist[local]
        size = half.fusion_norm(dist)
        ratio = g.fusion_norm(dist)/size if size > 0 else 1/(2*len(dist))
        for strength in STRENGTHS:
            trial = len(models)
            fits = []
            for graph, scale in ((g, 1.), (half, ratio)):
                p = replace(base, fusion=strength*scale)
                info = {}
                tic = perf_counter()
                theta, h = fit(graph, p, initial_pair=pair, rate=RATE,
                               diagnostics=info, keep_distances=True)
                elapsed = perf_counter()-tic
                if not np.isfinite(h).all() or np.any(np.diff(h) > 0):
                    raise ArithmeticError('Expected a finite nonincreasing objective')
                fits.append(theta)
                shrunk = edge_ratios(lengths, info['edge_distances'][local])
                trials.append(dict(trial=trial, p=graph.p, init=kind, profile=index,
                                   width=width, reg=reg, ridge=p.ridge, local=p.local, rate=RATE,
                                   factor=p.factor, l1=p.l1, strength=strength, fusion=p.fusion,
                                   inner=p.inner, outer=p.outer, smooth=p.smooth, steps=len(h)-1,
                                   fit_s=elapsed, initial=h[0], final=h[-1],
                                   start_median_edge=np.median(lengths),
                                   start_mean_edge=lengths.mean(), **shrunk,
                                   val_start=costs[-1], val_rmse=score(theta, q, means, truth)))
            np.testing.assert_allclose(trials[-1]['initial'], trials[-2]['initial'], rtol=1e-10)
            models.append(fits)
    losses = np.array([r['val_rmse'] for r in trials]).reshape(len(models), 2)
    jointly = losses.mean(1).argmin()
    chosen = dict(independent=losses.argmin(0), joint=(jointly, jointly))
    return trials, models, starts, chosen, int(np.argmin(costs))


def run(x, y, name, seed, n):
    g, val, truth, test, targets, means = split(x, y, name, seed, n)
    trials, models, starts, chosen, best = select(g, val, truth, means, name)
    info = dict(dataset=name, seed=seed, ntrain=n, nval=200, ntest=200)
    q = queries(g, test)
    results, errors, controls = [], {}, {}
    for policy, indices in chosen.items():
        for k, j in enumerate(indices):
            r = trials[2*j+k]
            for idx in (r['profile'], best):
                if idx not in controls:
                    controls[idx] = score(starts[idx], q, means, targets)
            if (j, k) not in errors:
                errors[j, k] = score(models[j][k], q, means, targets)
            results.append(dict(**info, policy=policy, **r, test_rmse=errors[j,k],
                                start_rmse=controls[r['profile']], selected_start=best,
                                selected_start_rmse=controls[best]))
    return results, [dict(**info, **r) for r in trials]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('name', choices=('SARCOS', 'RF1'))
    parser.add_argument('--cache', default='.cache')
    parser.add_argument('--out', type=Path, default=Path('results/power/v5'))
    parser.add_argument('--seed', type=int, default=210270)
    parser.add_argument('--repeats', type=int, default=10)
    args = parser.parse_args()
    if args.repeats < 1 or args.seed < 0:
        parser.error('Need positive repeats and a nonnegative seed')
    name = args.name
    xs, ys = load('SARCOS_full' if name == 'SARCOS' else name, args.cache)
    if not all(np.array_equal(xs[0], other) for other in xs):
        raise ValueError('Expected common designs')
    x, y = xs[0], np.column_stack(ys)
    del xs
    args.out.mkdir(parents=True, exist_ok=True)
    summary = args.out/f'{name}_{args.seed}.csv'
    trace = summary.with_name(summary.stem+'_trials.csv')
    if summary.exists() or trace.exists():
        parser.error('Choose an unused output folder or seed')
    with summary.open('x', newline='') as dest, trace.open('x', newline='') as log:
        for n in SIZES:
            for seed in range(args.seed, args.seed+args.repeats):
                rows, trials = run(x, y, name, seed, n)
                if n == SIZES[0] and seed == args.seed:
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
    main()
