"""Compare paired SARCOS validation grids with the v17 initializer. See speed18.md."""
from argparse import ArgumentParser
from hashlib import sha256
import importlib.util
from pathlib import Path
from statistics import median
import sys
from time import process_time_ns
from unittest.mock import patch

import numpy as np

from audit_tuning import check, read
from fast_models import metrics
from refine import Fold, trials
from repeated import load, partition
from speed16 import save

CASES = (('MTPL', 'SARCOS'), ('MMTPL', 'SARCOS_full'))
ARMS = ('v17', 'v18')
FIRST, COUNT, REPEATS = 1812700, 8, 2
HASHES = {'initializers': '6031f1c4d0e250a1ea4abc8840f55097657716c79e57e93fe6e32dda5f7c5544',
          'refine': 'e995d30956fd782d474f54c567d25c461dcb2c99d1150832f25d48286c11167a'}


def reference(folder):
    """Import only the two compared source files from commit 049b0bd."""
    def previous(name):
        path = folder / (name+'.py')
        check(sha256(path.read_bytes()).hexdigest() == HASHES[name], 'Wrong v17 source')
        spec = importlib.util.spec_from_file_location('_v17_'+name, path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    with patch.dict(sys.modules, initializers=previous('initializers')):
        return previous('refine').Fold


def measure(cls, x, y, method):
    before = process_time_ns()
    fold = cls(x[0], y[0], x[1], 'SARCOS', method, False)
    init = 0
    scores, arrays = [], []
    for trial in trials('SARCOS'):
        tick = process_time_ns()
        pair, _ = fold.initialize(trial)
        init += process_time_ns()-tick
        pred, hist = fold.run(trial, 'full', pair)
        scores.append(float(metrics(y[1], pred)['rmse']))
        arrays.extend((*pair, hist, pred))
    choice = int(np.argmin(scores))
    elapsed = process_time_ns()-before
    arrays.extend((fold.g.i, fold.g.j, fold.g.w, *fold.query))
    digest = sha256()
    raw = []
    for a in arrays:
        check(np.isfinite(a).all(), 'Nonfinite fit or prediction')
        raw.append(a.tobytes())
        digest.update(len(raw[-1]).to_bytes(8, 'little'))
        digest.update(raw[-1])
    size = fold._tangent.size if cls is Fold else 0
    return raw, dict(init_ns=init, grid_ns=elapsed, cache_bytes=size,
                     scores='|'.join(map(str, scores)), choice=choice, digest=digest.hexdigest())


def experiment(folder, cache, old, limit):
    folder.mkdir(parents=True, exist_ok=True)
    check(not any(folder.glob('*.csv')), 'Use a fresh output directory')
    classes = dict(v17=reference(old), v18=Fold)
    rows = []
    for method, source in CASES:
        raw = load(source, cache)
        for seed in range(FIRST-1, FIRST+COUNT):
            x, y = partition(*raw, 'SARCOS', method, seed, limit=limit)
            check(len(x[0]) == 7 and sum(map(len, y[1])) == 7*limit//5, 'Changed data')
            for rep in range(1 if seed < FIRST else REPEATS):
                order = ARMS if (seed+rep) % 2 == 0 else ARMS[::-1]
                record = dict(method=method, dataset=source, limit=limit, seed=seed, first=order[0])
                states = {}
                for arm in order:
                    states[arm], results = measure(classes[arm], x, y, method)
                    record.update({arm+'_'+k:v for k, v in results.items()})
                check(states['v17'] == states['v18'], 'Changed graph, initialization, loss or predictions')
                if seed >= FIRST:
                    rows.append(record)
            print(method, seed, flush=True)
    save(folder/'pairs.csv', rows)
    save(folder/'summary.csv', summarize(rows, limit))


def summarize(rows, limit):
    size = COUNT*REPEATS
    check(len(rows) == size*len(CASES), 'Incomplete pairs')
    result = []
    for idx, (method, source) in enumerate(CASES):
        group = rows[idx*size:(idx+1)*size]
        tasks, n = (7, limit*6//10) if method == 'MTPL' else (1, limit*7//10)
        cache = tasks*n*(n+21)*8
        for j, r in enumerate(group):
            i, rep = divmod(j, REPEATS)
            check((r['method'], r['dataset'], int(r['limit']), int(r['seed']), r['first']) ==
                  (method, source, limit, FIRST+i, ARMS[(i+rep) % 2]), 'Wrong split or order')
            for field in ('digest', 'scores', 'choice'):
                check(r['v17_'+field] == r['v18_'+field] == group[j-rep]['v17_'+field],
                      'Parity failure')
            digest = r['v17_digest']
            check(len(digest) == 64 and len(bytes.fromhex(digest)) == 32, 'Bad digest')
            scores = list(map(float, r['v17_scores'].split('|')))
            check(len(scores) == 3 and all(0 <= v < float('inf') for v in scores)
                  and int(r['v17_choice']) == scores.index(min(scores)), 'Invalid choice')
            check(int(r['v17_cache_bytes']) == 0 and int(r['v18_cache_bytes']) == cache,
                  'Invalid cache usage')
            for arm in ARMS:
                check(0 < int(r[arm+'_init_ns']) < int(r[arm+'_grid_ns']), 'Bad timing')
        for scope in ('init', 'grid'):
            def times(arm):
                v = [int(r[arm+'_'+scope+'_ns']) for r in group]
                return [median(v[i:i+REPEATS]) for i in range(0, size, REPEATS)]
            old, new = map(times, ARMS)
            result.append(dict(method=method, dataset=source, limit=limit, scope=scope,
                               seeds=COUNT, repeats=REPEATS, cache_bytes=cache,
                               v17_s=median(old)/1e9, v18_s=median(new)/1e9,
                               speedup=median(old)/median(new),
                               wins=sum(b < a for a, b in zip(old, new))))
    return result


def audit(folder, limit):
    rows = summarize(read(folder/'pairs.csv'), limit)
    check(read(folder/'summary.csv') == [{k:str(v) for k, v in r.items()} for r in rows],
          'Summary mismatch')
    for r in rows:
        print(r['method'], r['scope'], round(r['speedup'], 3), r['wins'])


def replay(folder, cache, limit):
    """Reconstruct the first seed for both methods without importing old code."""
    rows = read(folder/'pairs.csv')
    for i, (method, source) in enumerate(CASES):
        row = rows[i*COUNT*REPEATS]
        x, y = partition(*load(source, cache), 'SARCOS', method, FIRST, limit=limit)
        _, actual = measure(Fold, x, y, method)
        check(all(row['v18_'+key] == str(actual[key])
                  for key in ('digest', 'scores', 'choice', 'cache_bytes')), 'Replay mismatch')
    print('Matched first-seed v18 factors, losses, predictions and choices')


def synthetic():
    """Verify bounded reuse, mutation invalidation and no change in warm factors."""
    from initializers import TangentDistances, cdist

    rng = np.random.default_rng(1812)
    x = rng.normal(size=(31, 16))[:, ::2]
    size = x.nbytes + 8*len(x)**2
    cache = TangentDistances(size)
    for bad in (-1, 0.5):
        with np.testing.assert_raises(ValueError):
            TangentDistances(bad)
    with patch('initializers.cdist', wraps=cdist) as distance:
        for gamma in (.1, .2, .1):
            expected = np.exp(-gamma*cdist(x, x, 'sqeuclidean'))
            np.testing.assert_array_equal(cache.kernel(0, x, gamma), expected)
        check(cache.size == size and distance.call_count == 1, 'No reuse')
        x[0, 3] += 1.
        for task in (0, 1, 1):
            expected = np.exp(-gamma*cdist(x, x, 'sqeuclidean'))
            np.testing.assert_array_equal(cache.kernel(task, x, gamma), expected)
        check(distance.call_count == 4 and cache.size == size, 'Stale entry or excess memory')
    for method, _ in CASES:
        xs = [np.column_stack((x, np.ones(len(x))))]*3
        if method == 'MTPL':
            xs = [a.copy() for a in xs]
        ys = [rng.normal(size=len(x)) for _ in xs]
        args = (xs, ys, [a[:9] for a in xs], 'SARCOS', method, False)
        cold, warm = Fold(*args, distance_bytes=0), Fold(*args)
        for t in trials('SARCOS'):
            (a, f), control = cold.initialize(t)
            (b, v), cached = warm.initialize(t)
            np.testing.assert_array_equal(a, b)
            np.testing.assert_array_equal(f, v)
            np.testing.assert_array_equal(control(xs), cached(xs))
        check(cold._tangent.size == 0 and warm._tangent.size == size*(
            3 if method == 'MTPL' else 1), 'Incorrect shared-design cache size')
        warm.g.ys[-1][0] = np.nan
        with np.testing.assert_raises(ValueError):
            warm.initialize(t)
    print('Tangent cache, mutation, finite inputs and warm-start parity passed')


if __name__ == '__main__':
    p = ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, default=Path('results/speed18'))
    p.add_argument('--cache', default='.cache')
    p.add_argument('--limit', type=int, choices=(500, 1000), default=500)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument('--reference', type=Path, help='Directory with the two v17 modules')
    group.add_argument('--audit', action='store_true')
    group.add_argument('--check', action='store_true')
    group.add_argument('--replay', action='store_true')
    a = p.parse_args()
    if a.check:
        synthetic()
    else:
        if a.reference:
            experiment(a.out, a.cache, a.reference, a.limit)
        audit(a.out, a.limit)
        if a.replay:
            replay(a.out, a.cache, a.limit)
