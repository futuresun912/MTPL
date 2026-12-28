"""Training-only audit of one post-fit scale step. See factor_scale.md."""
from argparse import ArgumentParser
from dataclasses import replace
from pathlib import Path
from statistics import mean, median
from time import process_time_ns

import numpy as np

from audit_tuning import check, read
from audit_controlled import COUNTS
from balance_check import balance
from controlled import Fold, METHODS, NAMES, candidates, lift, provider
from factor_scale import equilibrate, penalties, restrict, scales, shift
from fast_models import Graph, Params, combine, dot, fit, objective, parameters
from repeated import load, partition
from tune import save

SEEDS = range(620270, 620280)
INDICES = (0, 13)


def run(method, name, raw, seed):
    # Pass only training rows to Fold, even for the unused query argument.
    x, y = partition(*raw, name, method, seed)
    fold = Fold(method, name, x[0], y[0], [v[:1] for v in x[0]])
    g = fold.g
    for index in INDICES:
        plan = candidates(name, method)[index]
        p = plan.params()
        pair = fold.study.initialize(plan)
        if method == 'MTPL':
            p = replace(p, rank=3, outer=2)
            pair = lift(g, pair)
        else:
            pair, _ = balance(g, p, pair, 'full')
        info = {}
        tick = process_time_ns()
        theta, hist = fit(g, p, initial_pair=pair, warm_steps=int(method == 'MTPL'),
                          rate=plan.rate, diagnostics=info, keep_factors=True)
        fit_s = (process_time_ns()-tick)*1e-9
        a, b = info['pair']
        tick = process_time_ns()
        updated = equilibrate(g, p, (a, b))
        extra_s = (process_time_ns()-tick)*1e-9
        after = parameters(g, *updated)
        np.testing.assert_allclose(theta, after, rtol=1e-10, atol=1e-11)
        z = shift(g, b)
        np.testing.assert_allclose(g.dist(z), g.dist(b), rtol=1e-10, atol=1e-11)
        yield dict(method=method, dataset=name, seed=seed, profile=index, n=g.n,
                   before=hist[-1], shifted=objective(g, a, z, p)[0],
                   after=objective(g, *updated, p)[0],
                   l1_before=np.abs(b).sum(), l1_shifted=np.abs(z).sum(),
                   l1_after=np.abs(updated[1]).sum(), size=b.size,
                   nnz_before=np.count_nonzero(b), nnz_after=np.count_nonzero(updated[1]),
                   max_theta=np.max(np.abs(theta-after)),
                   max_prediction=np.max(np.abs(dot(g.x, theta)-dot(g.x, after))),
                   fit_s=fit_s, extra_s=extra_s)


def summary(rows):
    expected = {(m, d, s, i) for m in METHODS for d in NAMES for s in SEEDS for i in INDICES}
    keys = {(r['method'], r['dataset'], int(r['seed']), int(r['profile'])) for r in rows}
    check(keys == expected and len(rows) == len(expected), 'Incomplete or repeated scale records')
    for m in METHODS:
        for d in NAMES:
            group = [r for r in rows if r['method'] == m and r['dataset'] == d]
            for r in group:
                vals = {k: float(v) for k, v in r.items() if k not in ('method', 'dataset')}
                check(all(0 <= x < float('inf') for x in vals.values()), 'Invalid diagnostic')
                expected_n = COUNTS[m, d][0]
                columns = 3 if m == 'MTPL' else (14 if d == 'Computer' else 17)
                tasks = 190 if d == 'Computer' else 42
                check(int(r['n']) == expected_n and int(r['size']) == columns*(expected_n+tasks),
                      'Wrong training count or loading dimensions')
                check(0 < vals['before'] and vals['after'] <= vals['before'] and
                      vals['shifted'] <= vals['before']*(1+1e-11), 'Nonmonotone objective')
                check(0 < vals['l1_before'] and
                      vals['l1_shifted'] <= vals['l1_before']*(1+1e-11), 'Invalid shift')
                check(max(vals['max_theta'], vals['max_prediction']) < 1e-9,
                      'Prediction changed')
                check(max(int(r['nnz_before']), int(r['nnz_after'])) <= vals['size'] and
                      min(vals['size'], vals['fit_s'], vals['extra_s']) > 0, 'Invalid count or time')

            def change(key, old):
                return 100*mean(1-float(r[key])/float(r[old]) for r in group)

            def column(key):
                return [float(r[key]) for r in group]

            yield dict(method=m, dataset=d, fits=len(group),
                       objective_drop_pct=change('after', 'before'),
                       shift_drop_pct=change('shifted', 'before'),
                       l1_shift_drop_pct=change('l1_shifted', 'l1_before'),
                       l1_drop_pct=change('l1_after', 'l1_before'),
                       zeros_before_pct=change('nnz_before', 'size'),
                       zeros_after_pct=change('nnz_after', 'size'),
                       max_theta=max(column('max_theta')), max_prediction=max(column('max_prediction')),
                       fit_ms=1000*median(column('fit_s')), extra_ms=1000*median(column('extra_s')))


def self_test():
    rng = np.random.default_rng(897)
    u = np.array([1., 0., 1., 8., 2.])
    v = np.array([4., 2., 0., 0., 9.])
    q = np.array([0., 3., 0., 4., 2.])
    for power in (1, 2):
        c = scales(u, v, q, power)
        good = (u > 0) & ((v+q) > 0)
        np.testing.assert_allclose((power*u*c**(power+2))[good], (v*c+q)[good], rtol=1e-12)
        np.testing.assert_array_equal(c[~good], 1.)
    for n in ((7, 7, 7), (8, 9, 12)):
        xs = [rng.normal(size=(k, 4)) for k in n]
        ys = [rng.normal(size=k) for k in n]
        for method in METHODS:
            g = Graph(xs, ys, method)
            p = Params(1., 0., .1, .25, .5, .2, rank=3, outer=2, inner=2)
            a = rng.normal(size=(g.T, g.d) if method == 'MMTPL' else (g.T, g.d, 3))
            b = rng.normal(size=(g.T+g.n, a.shape[-1]))+.5
            b[g.T+1] = b[g.T]  # a fused edge can have zero distance
            z = shift(g, b)
            np.testing.assert_allclose(combine(g, b), combine(g, z), atol=1e-13)
            np.testing.assert_allclose(g.dist(b), g.dist(z), atol=1e-13)
            np.testing.assert_allclose(shift(g, z), z, atol=1e-13)
            check(np.abs(z).sum() <= np.abs(b).sum()+1e-12, 'Shift increased the L1 norm')
            u, v, q = penalties(g, a, z, p)
            np.testing.assert_allclose(q.sum(), p.fusion*g.fusion_norm(g.dist(z)))
            c = np.exp(rng.normal(size=z.shape[1]))
            check(p.fusion*g.fusion_norm(g.dist(z/c)) <= .5*(q@(1+c**-2))+1e-12,
                  'Invalid fusion bound')
            for part in ('full', 'global', 'local'):
                pair = restrict(g, (a, b), part)
                original = tuple(x.copy() for x in pair)
                new = equilibrate(g, p, pair, part)
                for x, y in zip(pair, original, strict=True):
                    np.testing.assert_array_equal(x, y)
                np.testing.assert_allclose(parameters(g, *new), parameters(g, *pair), atol=1e-11)
                check(objective(g, *new, p)[0] <= objective(g, *pair, p)[0],
                      'Post-fit step increased the objective')
                if part == 'global':
                    np.testing.assert_array_equal(new[1][g.T:], 0.)
                elif part == 'local':
                    np.testing.assert_array_equal(new[1][:g.T], 0.)
            zero = equilibrate(g, p, (0.*a, 0.*b))
            np.testing.assert_array_equal(parameters(g, *zero), 0.)
            info = {}
            theta, h = fit(g, p, initial_pair=(a, b), diagnostics=info, keep_factors=True)
            np.testing.assert_allclose(parameters(g, *info['pair']), theta)
            np.testing.assert_allclose(objective(g, *info['pair'], p)[0], h[-1])
            with np.testing.assert_raises(ValueError):
                equilibrate(g, p, (a, b), 'global')
            with np.testing.assert_raises(ValueError):
                equilibrate(g, p, (a, b), 'local')
            with np.testing.assert_raises(ValueError):
                equilibrate(g, replace(p, factor=-1.), (a, b))
            with np.testing.assert_raises(ValueError):
                equilibrate(g, p, (a, b[1:]))
            if method == 'MMTPL':
                with np.testing.assert_raises(ValueError):
                    equilibrate(g.with_power(.5), p, (a, b))
    print('Median shifts, fusion bound, stationarity, restrictions and predictions passed.')


def main():
    p = ArgumentParser(description=__doc__)
    group = p.add_mutually_exclusive_group(required=True)
    for key in ('check', 'run', 'audit'):
        group.add_argument('--'+key, action='store_true')
    p.add_argument('--cache', default='.cache')
    p.add_argument('--out', type=Path, default=Path('results/scale'))
    args = p.parse_args()
    if args.check:
        self_test()
        return
    path, table = args.out/'fits.csv', args.out/'summary.csv'
    if args.run:
        if path.exists() or table.exists():
            p.error('Choose a new output directory')
        args.out.mkdir(exist_ok=True, parents=True)
        rows = []
        for name in NAMES:
            raw = load(name, args.cache)
            if name == 'Parkinsons':
                raw = provider(name).transform(raw)
            for method in METHODS:
                for seed in SEEDS:
                    rows.extend(run(method, name, raw, seed))
                print(method, name, 'complete', flush=True)
        save(path, rows)
    result = list(summary(read(path)))
    if table.exists():
        check(read(table) == [{k: str(v) for k, v in r.items()} for r in result],
              'Inconsistent summary')
    else:
        save(table, result)
    print('Verified 80 post-fit representations.')


if __name__ == '__main__':
    main()
