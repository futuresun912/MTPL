"""Test native Weber prediction and optionally time it against an older library."""
from argparse import ArgumentParser
from math import sqrt, isfinite
import os
from pathlib import Path
from statistics import median
from time import process_time_ns
from unittest.mock import patch

import numpy as np

from audit_tuning import read
from fast_models import Graph, Params, fit, native_predict, parameters, queries, start
from repeated import load, partition
from tune import save

CASES = (('MMTPL', 'Computer'), ('MMTPL', 'Parkinsons'), ('MMTPL', 'WQ'), ('MTPL', 'School'))
PARTS = ('start', 'full', 'global')


def total(values):
    # Python 3.12+ sum uses compensation. Match native left-to-right addition.
    result = 0.
    for value in values:
        result += value
    return result


def scalar(theta, q):
    """Direct reference using the native per-query stopping rule."""
    x, owner, neighbor, weights = q
    out = []
    for i, row in enumerate(x.tolist()):
        subset = owner == i
        v = theta[neighbor[subset]].tolist()
        w = weights[subset].tolist()
        z = [total(a*b for a, b in zip(w, col))/total(w) for col in zip(*v)]
        for _ in range(60):
            force = [0.]*len(z)
            denom = hit = 0.
            for t, mass in zip(v, w):
                delta = [a-b for a, b in zip(t, z)]
                norm2 = total(dx*dx for dx in delta)
                if norm2 <= 1e-24:
                    hit += mass
                    continue
                scale = mass/sqrt(norm2)
                denom += scale
                force = [a+scale*b for a, b in zip(force, delta)]
            fn = sqrt(total(a*a for a in force))
            if fn <= hit or not denom:
                break
            step = (1-hit/fn)/denom
            z = [a+b*step for a, b in zip(z, force)]
            if fn*step < 1e-10:
                break
        out.append(total(a*b for a, b in zip(row, z)))
    return np.array(out)


def compare(a, b):
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ArithmeticError('Nonfinite predictions')
    np.testing.assert_allclose(a, b, rtol=1e-12, atol=1e-12)
    return float(np.max(np.abs(a-b)))


def check():
    rng = np.random.default_rng(613)
    for d in (1, 2, 14, 17, 65):
        ns = [1, 3, 5, 5, 5, 5, 6, 7, 15, 5]
        rows = np.repeat(np.arange(len(ns)), ns)
        idx = np.arange(len(rows))
        theta = np.asfortranarray(rng.normal(size=(len(rows), d)))
        x = rng.normal(size=(len(ns), d))
        mass = rng.uniform(.1, 1., size=len(rows))
        for i in (1, 2, 3, 6, 7):
            theta[rows == i, :-1] = rng.normal(size=d-1)
        for i, v in ((2, 1.), (7, 2e6)):
            theta[rows == i] = v
        # A coincident vertex with enough weight to absorb the force.
        theta[rows == 4] = 0.
        theta[rows == 4, -1] = [-2., 0., 0., 0., 2.]
        mass[rows == 4] = 1.
        theta[rows == 9] *= 1e-12
        q = x, rows, idx, mass
        compare(scalar(theta, q), native_predict(theta, q))
    print('Single and tied neighbors, general and intercept-only prediction checks passed.')


def paired(theta, q, reference, native, repeats, batch):
    for rep in range(repeats+1):
        order = [('v6', reference), ('native', native)]
        if rep % 2 == 0:
            order.reverse()
        pred = {}
        row = dict(pair=rep, first=order[0][0])
        for label, path in order:
            with patch.dict(os.environ, MTPL_WEBER_LIB=path):
                t = process_time_ns()
                for _ in range(batch):
                    pred[label] = native_predict(theta, q)
                row[label+'_s'] = (process_time_ns()-t)*1e-9/batch
        row['max_abs'] = compare(pred['v6'], pred['native'])
        if rep:
            yield row


def stats_for(rows):
    old, new = (median(float(r[k]) for r in rows) for k in ('v6_s', 'native_s'))
    return dict(pairs=len(rows), v6_s=old, native_s=new, speedup=old/new,
                wins=sum(float(r['native_s']) < float(r['v6_s']) for r in rows),
                max_abs=max(float(r['max_abs']) for r in rows))


def audit(folder):
    """Recompute medians and check order, coverage and recorded differences."""
    pairs = read(folder/'pairs.csv')
    summary = read(folder/'summary.csv')
    grid = [(m, d, p) for m, d in CASES for p in PARTS]
    def key(row):
        return row['method'], row['dataset'], row['part']
    if [key(r) for r in summary] != grid:
        raise ValueError('Incomplete or unordered benchmark summary')
    count = int(summary[0]['pairs'])
    if count < 1 or [key(r) for r in pairs] != [k for k in grid for _ in range(count)]:
        raise ValueError('Wrong number or order of pairs')
    for result in summary:
        rows = [r for r in pairs if key(r) == key(result)]
        for i, r in enumerate(rows, start=1):
            if int(r['pair']) != i or r['first'] != ('v6' if i % 2 else 'native'):
                raise ValueError('Expected alternating pair order')
            for field in ('seed', 'features', 'queries', 'neighbors', 'batch'):
                if r[field] != result[field]:
                    raise ValueError('Benchmark metadata mismatch')
            if not all(0 < float(r[k]) < float('inf') for k in ('native_s', 'v6_s')):
                raise ValueError('Invalid CPU times')
            if not isfinite(float(r['max_abs'])) or float(r['max_abs']) < 0:
                raise ValueError('Invalid absolute difference')
        if any(float(result[k]) != value for k, value in stats_for(rows).items()):
            raise ValueError('Summary does not match recorded pairs')
    print(f'Checked {len(pairs)} CPU pairs and {len(summary)} summaries.')


def main():
    ap = ArgumentParser(description=__doc__)
    ap.add_argument('--audit', type=Path, help='Check timing logs offline and exit')
    ap.add_argument('--reference', help='Path to the preceding shared library')
    ap.add_argument('--out', type=Path)
    ap.add_argument('--cache', default='.cache')
    ap.add_argument('--seed', type=int, default=100270)
    ap.add_argument('--batch', type=int, default=5)
    ap.add_argument('--repeats', type=int, default=7)
    args = ap.parse_args()
    if args.audit:
        audit(args.audit)
        return
    lib = os.environ.get('MTPL_WEBER_LIB')
    if not lib or min(args.batch, args.repeats) < 1:
        ap.error('Set MTPL_WEBER_LIB and use positive counts')
    check()
    if not args.out and not args.reference:
        return
    if not args.out or not args.reference or os.path.samefile(lib, args.reference):
        ap.error('Specify a different --reference and a fresh --out folder')
    args.out.mkdir(exist_ok=True, parents=True)
    trace, summary = args.out/'pairs.csv', args.out/'summary.csv'
    if trace.exists() or summary.exists():
        ap.error('Use a fresh output folder')
    trials, stats = [], []
    for method, name in CASES:
        x, y = partition(*load(name, args.cache), name, method, args.seed)
        g = Graph(x[0], [v-v.mean() for v in y[0]], method)
        q = queries(g, x[1])
        p = Params(16, 0., .2, .25, .125, .015625, rank=5, outer=3, inner=2)
        pair = start(g, p)
        for part in PARTS:
            theta = (parameters(g, *pair) if part == 'start' else
                     fit(g, p, part, initial_pair=pair)[0])
            meta = dict(method=method, dataset=name, part=part, seed=args.seed,
                        features=g.d, queries=len(q[0]), neighbors=len(q[1]), batch=args.batch)
            rows = list(paired(theta, q, args.reference, lib, args.repeats, args.batch))
            trials.extend(dict(**meta, **r) for r in rows)
            result = dict(**meta, **stats_for(rows))
            stats.append(result)
            print(name, part, result['speedup'], result['wins'], result['max_abs'], flush=True)
        save(trace, trials)
        save(summary, stats)
    audit(args.out)


if __name__ == '__main__':
    main()
