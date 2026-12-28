"""Compare streamed graph distances and full fits with the v9 edge library.

Run from the repository root with Linux, a trusted reference and the Python
environment from bench/TUNING.md. Keep FP contraction off for both builds.

    export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
    old=17afb4befe36faca95e7181f00e0a1f571c3be40
    mkdir v9_ref
    git show "$old:bench/edge_ops.cpp" > v9_ref/edge_ops.cpp
    for k in v9_ref/edge_ops bench/edge_ops bench/proximal bench/fast_factor
    do
        c++ -std=c++17 -O3 -ffp-contract=off -shared -fPIC "$k.cpp" -o "$k.so"
    done
    export MTPL_EDGE_LIB="$PWD/bench/edge_ops.so"
    export MTPL_PROX_LIB="$PWD/bench/proximal.so" MTPL_FACTOR_LIB="$PWD/bench/fast_factor.so"
    python bench/check_cache.py --v9 v9_ref/edge_ops.so --out results/eff
    python bench/check_cache.py --audit results/eff

Omit --out for synthetic tests only. Add --cache PATH for cached data.
GCC 10+ on x86-64 can dispatch to AVX at runtime. Add -DMTPL_SCALAR_EDGES
to the new edge build to exercise the scalar fallback on the same machine.

Only the edge library changes between paired runs. The distance benchmark
uses the final v9 training coefficients. Full fit times cover the entire
fit() call with fixed initialization and a prebuilt graph, excluding tuning
and prediction. No held-out labels are scored. After one warm pair, alternate
order and compare the last result from each batch exactly. Report median
process CPU time per call and paired wins separately for both workloads.
"""
from argparse import ArgumentParser
from copy import copy
import os
from pathlib import Path
from statistics import median

import numpy as np

from audit_tuning import check, read
from check_reduced import CASES, SEED, timed
from check_speed import compare
from edge_ops import Edges
from fast_models import Graph, Params, fit, start
from repeated import load, partition
from tune import save

PAIRS = 24
BATCH = {'distance': 32, 'fit': 4}


def reference(g, path):
    old = copy(g)
    old.stream = Edges(path, g.T+g.n, g.i, g.j)
    return old


def test(path):
    rng = np.random.default_rng(1044)
    current = os.environ.get('MTPL_EDGE_LIB')
    check(current and not os.path.samefile(current, path), 'Set a distinct MTPL_EDGE_LIB')
    # Strided inputs, tied rows, varied magnitudes, all lane and coordinate tails.
    for width in (1, 2, 3, 4, 5, 6, 7, 8, 14, 15, 17, 32, 65):
        v = rng.normal(size=(17, 2*width))[:, ::2]
        v *= 10.**rng.uniform(-8, 8, size=width)
        v[:3] = v[0]
        for count in (*range(9), 65):
            i, j = rng.integers(len(v), size=(2, count))
            a, b = (Edges(p, len(v), i, j).dist(v) for p in (path, current))
            compare((a,), (b,))
    # Mutate a validated list to exercise the C++ bounds checks.
    for pos in range(7):
        e = Edges(current, len(v), np.zeros(7), np.ones(7))
        e.j[pos] = -1 if pos % 2 else len(v)
        try:
            e.dist(v)
        except ValueError:
            continue
        raise ValueError('Invalid edge accepted')
    x = [rng.normal(size=(n, 9)) for n in (9, 10, 11)]
    y = [rng.normal(size=len(a)) for a in x]
    p = Params(4., .1, .2, .25, .001, .01, rank=5, outer=4, inner=3)
    for method, power in (('MTPL', 1.), ('MMTPL', 1.), ('MMTPL', .5)):
        g = Graph(x, y, method)
        if power == .5:
            g = g.with_power(power)
        pair = start(g, p)
        for part in ('full', 'local', 'global'):
            results = []
            for graph in (reference(g, path), g):
                info = {}
                result = fit(graph, p, part, initial_pair=pair, warm_steps=2,
                             keep_factors=True, keep_distances=True, diagnostics=info)
                results.append((*result, *info['pair'], info['edge_distances']))
            compare(*results)
    print('Passed 130 distance, 7 invalid endpoint and 9 synthetic fit checks.')


def summarize(rows):
    old, new = (median(float(r[k]) for r in rows) for k in ('v9_s', 'v10_s'))
    return dict(pairs=len(rows), v9_s=old, v10_s=new, speedup=old/new,
                wins=sum(float(r['v9_s']) > float(r['v10_s']) for r in rows),
                max_abs=max(float(r['max_abs']) for r in rows))


def audit(folder):
    pairs, summary = (read(folder/f'{k}.csv') for k in ('pairs', 'summary'))
    cases = [(m, d, op) for m, d in CASES for op in BATCH]
    check(len(summary) == len(cases) and len(pairs) == PAIRS*len(cases), 'Wrong row count')
    for k, (m, d, op) in enumerate(cases):
        group = summary[k]
        rows = pairs[k*PAIRS:(k+1)*PAIRS]
        check((group['method'], group['dataset'], group['op']) == (m,d,op), 'Wrong case')
        check(int(group['seed']) == SEED and int(group['batch']) == BATCH[op], 'Bad settings')
        check(all(int(group[j]) > 0 for j in ('train', 'edges', 'width')), 'Bad shape')
        check(0 < int(group['steps']) <= 3, 'Invalid target steps')
        keys = ('method', 'dataset', 'seed', 'train', 'edges', 'width', 'steps')
        if op == 'fit':
            check(all(group[j] == summary[k-1][j] for j in keys), 'Different graphs')
        for i, row in enumerate(rows, 1):
            check(all(row[j] == group[j] for j in (*keys, 'op', 'batch')), 'Metadata')
            check(int(row['pair']) == i and row['first'] == ('v9' if i%2 else 'v10'), 'Order')
            check(all(0 < float(row[j]) < float('inf') for j in ('v9_s','v10_s')), 'Bad time')
            check(float(row['max_abs']) == 0., 'Changed result')
        check(all(float(group[j]) == v for j, v in summarize(rows).items()), 'Bad summary')
    print(f'Verified {len(pairs)} CPU pairs and {len(summary)} summaries.')


def benchmark(args):
    check(os.environ.get('MTPL_FACTOR_LIB') and os.environ.get('MTPL_PROX_LIB'),
          'Enable both native solver libraries')
    args.out.mkdir(exist_ok=True, parents=True)
    pairs, stats = args.out/'pairs.csv', args.out/'summary.csv'
    check(not pairs.exists() and not stats.exists(), 'Use a fresh output folder')
    trials, results = [], []
    for method, name in CASES:
        x, y = partition(*load(name, args.cache), name, method, SEED)
        g = Graph(x[0], [t-t.mean() for t in y[0]], method)
        p = Params(16., 0., .2, .25, .125, .015625, rank=5, outer=3, inner=2)
        initial = start(g, p)
        graphs = dict(v9=reference(g, args.v9), v10=g)
        info = {}
        fit(graphs['v9'], p, initial_pair=initial, diagnostics=info, keep_factors=True)
        v = info['pair'][1]
        for op, batch in BATCH.items():
            meta = dict(method=method, dataset=name, seed=SEED, op=op, batch=batch,
                        train=g.n, edges=len(g.i), width=v.shape[1], steps=info['target_steps'])
            rows = []
            for i in range(PAIRS+1):
                order = ('v9','v10') if i % 2 else ('v10','v9')
                times, outputs = {}, []
                for key in order:
                    graph = graphs[key]
                    if op == 'distance':
                        sec, values = timed(lambda: (graph.dist(v),), batch)
                    else:
                        sec, values = timed(lambda: fit(graph, p, initial_pair=initial), batch)
                        check(len(values[1])-1 == meta['steps'], 'Inconsistent stopping')
                    times[key+'_s'] = sec
                    outputs.append(values)
                compare(*outputs)
                if i:
                    err = max(np.max(abs(a-b)) for a, b in zip(*outputs, strict=True))
                    rows.append(dict(**meta, pair=i, first=order[0], **times, max_abs=err))
            trials.extend(rows)
            result = dict(**meta, **summarize(rows))
            results.append(result)
            print(method, name, op, round(result['speedup'], 3), result['wins'], flush=True)
    save(pairs, trials)
    save(stats, results)
    audit(args.out)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--v9', type=Path)
    mode.add_argument('--audit', type=Path)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--cache', default='.cache')
    args = parser.parse_args()
    if args.audit:
        audit(args.audit)
    else:
        args.v9 = args.v9.resolve()
        test(args.v9)
        if args.out:
            benchmark(args)
