"""Measure full fits of the two native kernels against v8 with identical input.

From the repository root on Linux, using the dependencies in bench/TUNING.md:

    export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
    old=88a91c81e471e6cbdcbb4cba6366e7ae9fb69a45
    mkdir v8_ref
    for k in proximal fast_factor
    do
        git show "$old:bench/$k.cpp" > "v8_ref/$k.cpp"
        c++ -std=c++17 -O3 -ffp-contract=off -shared -fPIC "v8_ref/$k.cpp" -o "v8_ref/$k.so"
    done
    for k in edge_ops proximal fast_factor
    do
        c++ -std=c++17 -O3 -ffp-contract=off -shared -fPIC "bench/$k.cpp" -o "$k.so"
    done
    export MTPL_EDGE_LIB="$PWD/edge_ops.so"
    export MTPL_PROX_LIB="$PWD/proximal.so" MTPL_FACTOR_LIB="$PWD/fast_factor.so"
    python bench/check_speed.py --v8 v8_ref --out results/speed9
    python bench/check_speed.py --audit results/speed9

Omit --out to run only synthetic comparisons. Use --cache PATH for cached data.
Provide trusted reference libraries. The compiler can generate an AVX2 variant
on GCC/x86-64. The generic implementation also works without AVX2. Keep FP
contraction disabled in both builds to compare the exact accepted trajectories.

For each dataset use one training split, one untimed pair, then alternating
timed pairs of full fits. Each CPU time is an average over a batch. Check the
last coefficients and objective trajectory of every batch against v8. These
times exclude starting values, graph construction, tuning and prediction.
No held-out predictions are scored. The median time ratio and the number of
faster pairs describe this machine and workload only.
"""
from argparse import ArgumentParser
import os
from pathlib import Path
from statistics import median
from unittest.mock import patch

import numpy as np

from audit_tuning import check, read
from check_reduced import CASES, SEED, timed
from fast_models import Graph, Params, fit, start
from repeated import load, partition
from tune import save

PAIRS = 16
BATCH = 3


def libraries(folder):
    items = {'MTPL_PROX_LIB': 'proximal.so', 'MTPL_FACTOR_LIB': 'fast_factor.so'}
    old = {key: str((folder/name).resolve()) for key, name in items.items()}
    new = {key: os.environ.get(key) for key in items}
    check(os.environ.get('MTPL_EDGE_LIB'), 'Set MTPL_EDGE_LIB')
    for key in items:
        check(new[key] and not os.path.samefile(old[key], new[key]), f'Check {key}')
    return dict(v8=old, v9=new)


def compare(left, right):
    for a, b in zip(left, right, strict=True):
        check(np.isfinite(a).all(), 'Non-finite coefficients or objective')
        np.testing.assert_array_equal(a, b)


def test(libs):
    rng = np.random.default_rng(9412)
    count = 0
    for d, k in [(4, 1), (14, 3), (15, 5), (17, 7), (37, 9)]:
        # Cover short final blocks and exact multiples of four, with ties.
        x = [rng.normal(size=(n, d)) for n in (9, 10, 11, 12)]
        x[0][:7] = x[0][0]
        y = [rng.normal(size=len(a)) for a in x]
        p = Params(4., .1, .2, .25, .001, .01, rank=k, outer=4, inner=3)
        for method, power in (('MTPL', 1.), ('MMTPL', 1.), ('MMTPL', .5)):
            g = Graph(x, y, method)
            if power == .5:
                g = g.with_power(power)
            pair = start(g, p)
            for mode in ('full', 'local', 'global'):
                outputs = []
                for config in libs.values():
                    info = {}
                    with patch.dict(os.environ, config):
                        values = fit(g, p, mode, initial_pair=pair, warm_steps=2,
                                     local_fraction=.375, diagnostics=info,
                                     keep_factors=True, keep_distances=True)
                    outputs.append((*values, *info['pair'], info['edge_distances']))
                compare(*outputs)
                count += 1
    print(f'{count} exact synthetic v8/v9 comparisons passed.')


def summarize(rows):
    old, new = (median(float(r[k]) for r in rows) for k in ('v8_s', 'v9_s'))
    return dict(pairs=len(rows), v8_s=old, v9_s=new, speedup=old/new,
                wins=sum(float(r['v8_s']) > float(r['v9_s']) for r in rows),
                max_abs=max(float(r['max_abs']) for r in rows))


def audit(folder):
    pairs, summary = (read(folder/f'{k}.csv') for k in ('pairs', 'summary'))
    for data, count in ((summary, 1), (pairs, PAIRS)):
        check([(r['method'], r['dataset']) for r in data] ==
              [case for case in CASES for _ in range(count)], 'Wrong cases or order')
    for k, group in enumerate(summary):
        rows = pairs[k*PAIRS:(k+1)*PAIRS]
        check(int(group['seed']) == SEED and int(group['batch']) == BATCH, 'Bad settings')
        check(0 < int(group['steps']) <= 3 and int(group['edges']) > 0 and
              int(group['train']) > 0, 'Bad training shape or steps')
        for i, r in enumerate(rows, 1):
            check(int(r['pair']) == i and r['first'] == ('v8' if i % 2 else 'v9'), 'Order')
            check(all(r[j] == group[j] for j in ('train', 'edges', 'steps', 'batch', 'seed')),
                  'Metadata mismatch')
            check(all(0 < float(r[j]) < float('inf') for j in ('v8_s', 'v9_s')), 'Bad time')
            check(float(r['max_abs']) == 0., 'Fit changed')
        check(all(float(group[j]) == v for j, v in summarize(rows).items()), 'Bad summary')
    print(f'Verified {len(pairs)} v8/v9 full fit CPU pairs and {len(summary)} summaries.')


def benchmark(args, libs):
    args.out.mkdir(exist_ok=True, parents=True)
    pairs, stats = args.out/'pairs.csv', args.out/'summary.csv'
    check(not pairs.exists() and not stats.exists(), 'Use a fresh output folder')
    trials, results = [], []
    for method, name in CASES:
        x, y = partition(*load(name, args.cache), name, method, SEED)
        g = Graph(x[0], [t-t.mean() for t in y[0]], method)
        p = Params(16., 0., .2, .25, .125, .015625, rank=5, outer=3, inner=2)
        pair = start(g, p)
        rows = []
        for i in range(PAIRS+1):
            order = ('v8', 'v9') if i % 2 else ('v9', 'v8')
            times, outputs = {}, []
            for label in order:
                with patch.dict(os.environ, libs[label]):
                    sec, values = timed(lambda: fit(g, p, initial_pair=pair), BATCH)
                times[label+'_s'] = sec
                outputs.append(values)
            compare(*outputs)
            if not i:
                meta = dict(method=method, dataset=name, seed=SEED, train=g.n, edges=len(g.i),
                            batch=BATCH, steps=len(values[1])-1)
                continue
            check(len(values[1])-1 == meta['steps'], 'Inconsistent stopping')
            err = max(np.max(abs(a-b)) for a, b in zip(*outputs, strict=True))
            rows.append(dict(**meta, pair=i, first=order[0], **times, max_abs=err))
        trials.extend(rows)
        result = dict(**meta, **summarize(rows))
        results.append(result)
        print(method, name, round(result['speedup'], 3), result['wins'], flush=True)
    save(pairs, trials)
    save(stats, results)
    audit(args.out)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--v8', type=Path)
    mode.add_argument('--audit', type=Path)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--cache', default='.cache')
    args = parser.parse_args()
    if args.audit:
        audit(args.audit)
    else:
        libs = libraries(args.v8)
        test(libs)
        if args.out:
            benchmark(args, libs)
