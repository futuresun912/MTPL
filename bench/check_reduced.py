"""Check frozen-block fits and batched metrics against v7.

For single-thread timing from the repository root, first build edge_ops and
fast_factor and set MTPL_EDGE_LIB and MTPL_FACTOR_LIB per fast_factor.md.
Use the same compiler flags as below. Keep the v7 files in a fresh directory.

    export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
    old=b9b1ad67dcf8b864331bb921db967502bdba5329
    mkdir v7_ref
    git show "$old:bench/fast_models.py" > v7_ref/fast_models.py
    git show "$old:bench/proximal.cpp" > v7_ref/proximal.cpp
    for dir in bench v7_ref; do
        c++ -std=c++17 -O3 -ffp-contract=off -shared -fPIC \
            "$dir/proximal.cpp" -o "$dir/proximal.so"
    done
    export MTPL_PROX_LIB="$PWD/bench/proximal.so"
    python bench/check_reduced.py --v7 v7_ref --out results/reduced
    python bench/check_reduced.py --audit results/reduced

Run without arguments for synthetic checks. The timing command runs the
trusted v7 source and library. Supply --cache to reuse local datasets.
Both versions receive the same training factors and validation predictions.
One untimed pair precedes seven alternating pairs per condition. Fit timings
include all steps of fit(), excluding initialization, graph construction,
prediction and tuning. The separate metrics timings score fixed predictions
on validation labels. Test labels are never scored. Compare medians and wins,
since CPU times on a shared machine vary.
"""
from argparse import ArgumentParser
from importlib.util import module_from_spec, spec_from_file_location
import os
from pathlib import Path
from statistics import median
from time import process_time_ns
from unittest.mock import patch

import numpy as np

from audit_tuning import check, read
import fast_models as current
from repeated import load, partition
from tune import save

CASES = (('MTPL', 'School'), ('MTPL', 'Computer'), ('MMTPL', 'Computer'),
         ('MMTPL', 'Parkinsons'), ('MMTPL', 'WQ'))
PARTS = ('full', 'local', 'global', 'metrics')
PAIRS = 7
SEED = 100270


def test():
    """Compare restricted views with the same solver using unrestricted edges."""
    rng = np.random.default_rng(6401)
    for lengths in [(9, 10, 14), (13,)*3, (8,)]:
        x = [np.column_stack((rng.normal(size=(n, 5)), np.ones(n))) for n in lengths]
        x[0][:7] = x[0][0]
        y = [rng.normal(size=n) for n in lengths]
        for method, power in (('MTPL', 1.), ('MMTPL', 1.), ('MMTPL', .5)):
            g = current.Graph(x, y, method)
            if power == .5:
                g = g.with_power(power)
            params = current.Params(4., .5, .3, .25, .001, .01, rank=5, outer=4, inner=2)
            pair = current.start(g, params)
            for part in ('local', 'global'):
                def solve():
                    info = {}
                    outputs = current.fit(g, params, part, initial_pair=pair, warm_steps=2,
                                          local_fraction=.5, diagnostics=info,
                                          keep_distances=True, keep_factors=True)
                    return (*outputs, info['edge_distances'], *info['pair'])

                with patch.object(g, '_restricted', return_value=g):
                    expected = solve()
                actual = solve()
                for a, b in zip(expected, actual, strict=True):
                    np.testing.assert_array_equal(a, b)
                np.testing.assert_array_equal(actual[2], g.dist(actual[-1]))
                check(np.all(np.diff(actual[1]) <= 0), 'Objective increased')
            if g.stream is not None:
                np.testing.assert_array_equal(g.i, g.stream.i)
                np.testing.assert_array_equal(g.j, g.stream.j)
    for length in (1, 2, 4, 9, 63, 1024):
        y = [rng.normal(size=length) for _ in range(8)]
        y[0][:] = 3.
        pred = rng.normal(size=length*len(y))
        result = current.metrics(y, pred)
        if length == 1:
            check(result['undefined'] == len(y) and np.isnan(result['nmse']), 'Singleton')
        else:
            check(result['undefined'] == 1, 'Constant task')
            # Force the original per-task branch with non-contiguous views.
            reference = current.metrics([np.repeat(a, 2)[::2] for a in y], pred)
            check(result == reference, 'Batched variance changed a score')
    print('Restricted graph, half power, damping, continuation and metric checks passed.')


def timed(fn, batch):
    tic = process_time_ns()
    for _ in range(batch):
        result = fn()
    return (process_time_ns()-tic)*1.e-9/batch, result


def run(data, params, pair, y, pred, part, batch):
    for index in range(PAIRS+1):
        first = 'v7' if index % 2 else 'v8'
        row = dict(pair=index, first=first)
        results = []
        for label in (('v7', 'v8') if index % 2 else ('v8', 'v7')):
            model, graph, library = data[label]
            with patch.dict(os.environ, MTPL_PROX_LIB=library):
                if part == 'metrics':
                    elapsed, values = timed(lambda: model.metrics(y, pred), batch)
                    outputs = (np.array([values[k] for k in ('rmse', 'mae', 'nmse', 'undefined')]),)
                else:
                    elapsed, outputs = timed(
                        lambda: model.fit(graph, params, part, initial_pair=pair), batch)
                row[label+'_s'] = elapsed
                results.append(outputs)
        row['max_abs'] = 0.
        for old, new in zip(*results, strict=True):
            check(old.shape == new.shape and np.isfinite(old).all(), 'Invalid fit or scores')
            np.testing.assert_array_equal(old, new)
            row['max_abs'] = max(row['max_abs'], np.max(np.abs(old-new)))
        if index:
            yield row


def summary(rows):
    old, new = (median(float(r[k]) for r in rows) for k in ('v7_s', 'v8_s'))
    return dict(pairs=len(rows), v7_s=old, v8_s=new, speedup=old/new,
                wins=sum(float(r['v7_s']) > float(r['v8_s']) for r in rows),
                max_abs=max(float(r['max_abs']) for r in rows))


def audit(folder):
    stats, pairs = [read(folder/f'{name}.csv') for name in ('summary', 'pairs')]
    grid = [(m, d, part) for m, d in CASES for part in PARTS]

    def key(row):
        return row['method'], row['dataset'], row['part']

    check(list(map(key, stats)) == grid, 'Missing or reordered summaries')
    check(list(map(key, pairs)) == [k for k in grid for _ in range(PAIRS)], 'Wrong pairs')
    for result in stats:
        rows = [r for r in pairs if key(r) == key(result)]
        for i, r in enumerate(rows, start=1):
            check(int(r['pair']) == i and r['first'] == ('v7' if i % 2 else 'v8'), 'Order')
            check(int(r['seed']) == SEED and int(r['batch']) == (10 if r['part']=='metrics' else 2),
                  'Wrong seed or batch')
            check(all(r[k] == result[k] for k in ('seed', 'batch', 'train', 'edges')), 'Metadata')
            check(all(0 < float(r[k]) < float('inf') for k in ('v7_s', 'v8_s')), 'Bad timing')
            check(float(r['max_abs']) == 0., 'Fit or score discrepancy')
        check(all(float(result[k]) == v for k, v in summary(rows).items()), 'Bad summary')
    print(f'Verified {len(pairs)} v7/v8 CPU pairs and {len(stats)} summaries.')


def benchmark(args):
    lib = os.environ.get('MTPL_PROX_LIB')
    oldlib = (args.v7/'proximal.so').resolve()
    if (not lib or os.path.samefile(lib, oldlib) or not os.environ.get('MTPL_EDGE_LIB')
            or not os.environ.get('MTPL_FACTOR_LIB')):
        raise ValueError('Build and set the three native libraries and a separate v7 reference')
    spec = spec_from_file_location('v7_model', args.v7/'fast_models.py')
    old = module_from_spec(spec)
    spec.loader.exec_module(old)
    args.out.mkdir(exist_ok=True, parents=True)
    pairs, stats = args.out/'pairs.csv', args.out/'summary.csv'
    check(not pairs.exists() and not stats.exists(), 'Use a fresh output folder')
    trials, results = [], []
    for method, name in CASES:
        x, y = partition(*load(name, args.cache), name, method, SEED)
        train = [t-t.mean() for t in y[0]]
        g = current.Graph(x[0], train, method)
        data = {'v7': (old, old.Graph(x[0], train, method), str(oldlib)),
                'v8': (current, g, lib)}
        params = current.Params(16., 0., .2, .25, .125, .015625, rank=5, outer=3, inner=2)
        pair = current.start(g, params)
        # Use a simple fixed prediction for metric timing, with no test data.
        pred = np.repeat([t.mean() for t in y[0]], list(map(len, y[1])))
        for part in PARTS:
            batch = 10 if part == 'metrics' else 2
            meta = dict(method=method, dataset=name, part=part, seed=SEED,
                        train=g.n, edges=len(g.i), batch=batch)
            rows = list(run(data, params, pair, y[1], pred, part, batch))
            trials.extend(dict(**meta, **r) for r in rows)
            result = dict(**meta, **summary(rows))
            results.append(result)
            print(method, name, part, round(result['speedup'], 3), result['wins'], flush=True)
    save(pairs, trials)
    save(stats, results)
    audit(args.out)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--v7', type=Path, help='Trusted v7 Python and native reference directory')
    parser.add_argument('--out', type=Path)
    parser.add_argument('--cache', default='.cache')
    parser.add_argument('--audit', type=Path, help='Verify recorded results offline')
    args = parser.parse_args()
    if args.audit:
        audit(args.audit)
        return
    test()
    if args.v7 or args.out:
        if not args.v7 or not args.out:
            parser.error('Provide both --v7 and --out')
        benchmark(args)


if __name__ == '__main__':
    main()
