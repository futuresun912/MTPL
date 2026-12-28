"""Test factor kernels and benchmark otherwise identical accelerated fits."""
from argparse import ArgumentParser
from dataclasses import replace
import os
from pathlib import Path
from statistics import median
from time import process_time_ns
from unittest.mock import patch

import numpy as np
from fast_factor import block
from fast_models import Graph, Params, combine, design, dot, fit, start, step_factors
from repeated import load, partition
from tune import save


def check(reference, actual):
    if reference.shape != actual.shape or not np.isfinite(actual).all():
        raise ValueError('Inconsistent shapes or nonfinite values')
    np.testing.assert_allclose(reference, actual, rtol=1e-9, atol=1e-10)
    return np.max(np.abs(reference-actual))


def test(lib):
    rng = np.random.default_rng(4310)
    for sizes in ((11, 14, 18), (12,)*3):
        x = [np.column_stack((rng.normal(size=(n, 6)), np.ones(n))) for n in sizes]
        x[0][:7] = x[0][0]  # neighbors with ties
        y = [rng.normal(size=n) for n in sizes]
        for method, rank, power in [('MTPL', 3, 1.), ('MTPL', 5, 1.), ('MTPL', 8, 1.),
                                    ('MMTPL', 7, 1.), ('MMTPL', 7, .5)]:
            g = Graph(x, y, method)
            if power != 1:
                g = g.with_power(power)
            p = Params(2., .2, .4, .3, .0003, .01, rank=rank, outer=4, inner=3)
            pair = start(g, p)
            original = [v.copy() for v in pair]
            a, f = [np.asfortranarray(rng.normal(size=v.shape)) for v in pair]
            check(dot(design(g, a), combine(g, f))-g.y, block(lib, g, a, f, p))
            for steps in (0, 1, 4):
                config = replace(p, inner=steps)
                for coef in (f, np.zeros_like(f)):
                    with patch.dict(os.environ, MTPL_FACTOR_LIB=''):
                        expected = step_factors(g, a, coef, config, rate=.5)
                    check(expected, block(lib, g, a, coef, config, rate=.5))
            for mode in ('full', 'local', 'global'):
                def solve():
                    return fit(g, p, mode, initial_pair=pair, warm_steps=2)
                with patch.dict(os.environ, MTPL_FACTOR_LIB=''):
                    ref, history = solve()
                with patch.dict(os.environ, MTPL_FACTOR_LIB=lib):
                    theta, actual = solve()
                check(ref, theta)
                check(history, actual)
                if np.any(np.diff(actual)>0):
                    raise ArithmeticError('Objective increased')
            for ref, v in zip(original, pair, strict=True):
                np.testing.assert_array_equal(ref, v)
            for invalid in (f[:-1], f[:, :-1]):
                with np.testing.assert_raises(ValueError):
                    block(lib, g, a, invalid, p, rate=1.)
            g.task[-1] = g.T
            with np.testing.assert_raises(ValueError):
                block(lib, g, a, f, p)
    print('Factor, residual, warm-start, ablation and trajectory checks passed.')


def measure(g, p, lib, repeats, batch):
    pair = start(g, p)
    timings = []
    # A separate measurement on the initial coefficients isolates A updates.
    def timed(function, count):
        tick = process_time_ns()
        for _ in range(count):
            answer = function()
        return answer, (process_time_ns()-tick)*1e-9/count

    for rep in range(repeats+1):
        order = ('v5', 'native') if rep % 2 else ('native', 'v5')
        results = {}
        row = dict(pair=rep, first=order[0])
        for label in order:
            with patch.dict(os.environ, MTPL_FACTOR_LIB=lib if label=='native' else ''):
                (theta, hist), row[label+'_fit_s'] = timed(
                    lambda: fit(g, p, initial_pair=pair), batch)
                a, row[label+'_factor_s'] = timed(lambda: step_factors(g, *pair, p), 5*batch)
                results[label] = theta, hist, a
        row['steps'] = len(results['v5'][1])-1
        for key, ref, native in zip(('theta', 'objective', 'a'),
                                    results['v5'], results['native'], strict=True):
            row['max_d'+key] = check(ref, native)
        if rep:
            timings.append(row)
    return timings


def summary(rows):
    result = dict(pairs=len(rows), steps=rows[0]['steps'])
    for name in ('fit', 'factor'):
        for label in ('v5', 'native'):
            key = f'{label}_{name}_s'
            result[key] = median(r[key] for r in rows)
        result[name+'_speedup'] = result[f'v5_{name}_s']/result[f'native_{name}_s']
        result[name+'_wins'] = sum(r[f'v5_{name}_s'] > r[f'native_{name}_s'] for r in rows)
    for key in ('max_dtheta', 'max_dobjective', 'max_da'):
        result[key] = max(r[key] for r in rows)
    return result


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--cache', default='.cache')
    parser.add_argument('--out', type=Path)
    parser.add_argument('--seed', type=int, default=100270)
    parser.add_argument('--repeats', type=int, default=7)
    parser.add_argument('--batch', type=int, default=3)
    args = parser.parse_args()
    lib = os.environ.get('MTPL_FACTOR_LIB')
    if not lib or min(args.repeats, args.batch) < 1:
        parser.error('Set MTPL_FACTOR_LIB and use positive repeat counts')
    test(lib)
    if not args.out:
        return
    if not all(os.environ.get(v) for v in ('MTPL_EDGE_LIB', 'MTPL_PROX_LIB')):
        parser.error('The v5 reference requires MTPL_EDGE_LIB and MTPL_PROX_LIB')
    args.out.mkdir(exist_ok=True, parents=True)
    trace, stats = args.out/'pairs.csv', args.out/'summary.csv'
    if trace.exists() or stats.exists():
        parser.error('Use a fresh output folder')
    trials, scores = [], []
    for method, name, power in [('MMTPL', 'Computer', 1.), ('MMTPL', 'Parkinsons', 1.),
                                ('MMTPL', 'WQ', 1.), ('MMTPL', 'WQ', .5),
                                ('MTPL', 'School', 1.), ('MTPL', 'Sales', 1.)]:
        x, y = partition(*load(name, args.cache), name, method, args.seed)
        g = Graph(x[0], [v-v.mean() for v in y[0]], method)
        if power != 1:
            g = g.with_power(power)
        p = Params(16, 0., .2, .25, .125, .015625, rank=5, outer=3, inner=2)
        meta = dict(method=method, dataset=name, p=power, seed=args.seed,
                    train=g.n, edges=len(g.i), batch=args.batch)
        rows = measure(g, p, lib, args.repeats, args.batch)
        trials.extend(dict(**meta, **r) for r in rows)
        stats_row = dict(**meta, **summary(rows))
        scores.append(stats_row)
        print(name, power, stats_row['fit_speedup'], stats_row['factor_speedup'], flush=True)
        save(trace, trials)
        save(stats, scores)


if __name__ == '__main__':
    main()
