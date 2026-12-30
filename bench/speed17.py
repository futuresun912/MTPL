"""Exact neighbor search, preparation and paired validation. See speed17.md."""
from argparse import ArgumentParser
from hashlib import sha256
import os
from pathlib import Path
from statistics import median
from time import process_time_ns
from unittest.mock import patch

import numpy as np

from audit_tuning import check, read
from edge_ops import _nearest, nearest5
from fast_models import metrics, neighbors
from speed16 import CASES, save

FIRST, COUNT, REPEATS = 1712700, 8, 4
ARMS = ('v16', 'v17')


def synthetic(path):
    """Check both native use and exact fallback against the SciPy implementation."""
    check(_nearest(path) is not None, 'Compile the new edge library first')
    rng = np.random.default_rng(17)
    def compare(x, q, same=False, k=5, packed=True):
        with patch.dict(os.environ, MTPL_EDGE_LIB=''):
            expected = neighbors(x, q, k, same)
        actual = neighbors(x, q, k, same)
        if k == 5:
            direct = nearest5(path, x, q, same)
            check((direct is not None) == packed, 'Unexpected native dispatch')
            if packed:
                for v, w in zip(direct, expected, strict=True):
                    np.testing.assert_array_equal(v, w)
        for v, w in zip(actual, expected, strict=True):
            np.testing.assert_array_equal(v, w)

    for d, n in ((1, 127), (13, 128), (22, 159), (57, 385), (65, 511)):
        # Noncontiguous, mixed magnitudes, training and independent queries.
        x = rng.normal(size=(n, d*2))[:, ::2]*10.**rng.uniform(-5., 5., size=d)
        x[1:7] = x[0]
        x = np.asfortranarray(x)
        compare(x, x, True)
        compare(x, x[::-3])
        compare(x, x[:30], k=3)
        compare(x, x[:20], k=8)
    x = np.arange(128., dtype=float)[:, None] + 1.
    x[5:8, 0] = [5., 5.+3e-14, 5.+9e-14]
    q = np.zeros((24, 1))
    compare(x, q)
    check(len(neighbors(x, q)[0]) == 7*len(q), 'Wrong near ties')
    compare(x.astype(np.float32), q, packed=False)
    x[:12] = 0.
    compare(x, q, packed=False)  # more ties than the entire output buffer
    print('Neighbor, boundary tie and fallback checks passed.', flush=True)


def measure(x, y, name, method, library):
    from refine import Fold, trials

    with patch.dict(os.environ, MTPL_EDGE_LIB=library):
        before = process_time_ns()
        fold = Fold(x[0], y[0], x[1], name, method, False)
        prepare = process_time_ns()-before
        preds, scores, losses = [], [], []
        for trial in trials(name):
            pair, _ = fold.initialize(trial)
            pred, h = fold.run(trial, 'full', pair)
            preds.append(pred)
            scores.append(float(metrics(y[1], pred)['rmse']))
            losses.append(h)
        choice = int(np.argmin(scores))
        grid = process_time_ns()-before
    state = (fold.g.i, fold.g.j, fold.g.w, *fold.query, *losses, *preds)
    check(all(np.isfinite(v).all() for v in state) and np.isfinite(scores).all(), 'Bad state')
    raw = tuple(v.tobytes() for v in state)
    digest = sha256()
    for v in raw:
        digest.update(len(v).to_bytes(8, 'little'))
        digest.update(v)
    return raw, dict(prepare_ns=prepare, grid_ns=grid, choice=choice, digest=digest.hexdigest(),
                     scores='|'.join(map(str, scores)))


def paired(raw, case, seed, libs, repeat=0):
    from repeated import partition

    method, source, width, n, count = case
    name = source.removesuffix('_full')
    x, y = partition(*raw, name, method, seed, limit=1000)
    check(x[0][0].shape[1] == width and sum(map(len, y[1])) == n, 'Changed fold')
    order = ARMS if (seed-FIRST+repeat) % 2 == 0 else ARMS[::-1]
    row = dict(method=method, dataset=source, seed=seed, first=order[0])
    values = {}
    for arm in order:
        state, result = measure(x, y, name, method, libs[arm])
        values[arm] = state, result['scores'], result['choice']
        row.update({arm+'_'+k: v for k, v in result.items()})
    check(values['v16'] == values['v17'], f'Changed graph, fit or choice on {case} {seed}')
    return row


def experiment(folder, cache, path, reference, repeats):
    from repeated import load

    check(not reference.samefile(path) and _nearest(reference) is None, 'Use the v16 reference')
    folder.mkdir(parents=True, exist_ok=True)
    check(not any(folder.glob('*.csv')), 'Use a new output folder')
    libs = dict(v16=str(reference.resolve()), v17=path)
    pairs = []
    for case in CASES:
        raw = load(case[1], cache)
        paired(raw, case, FIRST-1, libs)
        for seed in range(FIRST, FIRST+COUNT):
            for repeat in range(repeats):
                pairs.append(paired(raw, case, seed, libs, repeat))
            print(*case[:2], seed, flush=True)
    save(folder/'pairs.csv', pairs)
    save(folder/'summary.csv', summarize(pairs, repeats))


def summarize(pairs, repeats):
    """Check paired graph and trajectory digests, timings, choices and scores."""
    size = COUNT*repeats
    check(len(pairs) == size*len(CASES), 'Incomplete pairs')
    rows = []
    for index, (method, dataset, d, n, count) in enumerate(CASES):
        group = pairs[index*size:(index+1)*size]
        for k, r in enumerate(group):
            offset, repeat = divmod(k, repeats)
            check((r['method'], r['dataset'], int(r['seed']), r['first']) ==
                  (method, dataset, FIRST+offset, ARMS[(offset+repeat) % 2]), 'Missing or reordered split')
            check(all(r['v16_'+key] == r['v17_'+key] for key in ('digest', 'scores', 'choice')),
                  'Changed predictions, graph, trajectory or selection')
            check(all(r['v16_'+key] == group[k-repeat]['v16_'+key]
                      for key in ('digest', 'scores', 'choice')), 'Inconsistent repeats')
            digest = r['v17_digest']
            check(len(digest) == 64 and len(bytes.fromhex(digest)) == 32, 'Invalid digest')
            scores = list(map(float, r['v17_scores'].split('|')))
            check(len(scores) == count and all(0 <= v < float('inf') for v in scores)
                  and int(r['v17_choice']) == scores.index(min(scores)), 'Invalid selection')
            for arm in ARMS:
                check(0 < int(r[arm+'_prepare_ns']) < int(r[arm+'_grid_ns']), 'Bad timing')
        for scope in ('prepare', 'grid'):
            def per_seed(arm):
                times = [int(r[f'{arm}_{scope}_ns']) for r in group]
                return [median(times[k:k+repeats]) for k in range(0, size, repeats)]
            old, new = map(per_seed, ARMS)
            rows.append(dict(method=method, dataset=dataset, scope=scope, pairs=COUNT,
                             width=d, queries=n, trials=count,
                             v16_s=median(old)/1e9, v17_s=median(new)/1e9,
                             speedup=median(old)/median(new),
                             wins=sum(a > b for a, b in zip(old, new))))
    return rows


def audit(folder, repeats):
    summary = summarize(read(folder/'pairs.csv'), repeats)
    check(read(folder/'summary.csv') == [{k: str(v) for k, v in r.items()} for r in summary],
          'Edited summary')
    for r in summary:
        print(r['method'], r['dataset'], r['scope'], round(r['speedup'], 3), r['wins'])


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=Path('results/speed17'))
    parser.add_argument('--cache', default='.cache')
    parser.add_argument('--pilot', action='store_true', help='One pass per seed instead of four')
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--reference', type=Path)
    mode.add_argument('--check', action='store_true')
    mode.add_argument('--audit', action='store_true')
    args = parser.parse_args()
    repeats = 1 if args.pilot else REPEATS
    if args.audit:
        audit(args.out, repeats)
        return
    path = os.environ.get('MTPL_EDGE_LIB')
    if not path:
        parser.error('Set MTPL_EDGE_LIB')
    synthetic(path)
    if args.reference:
        experiment(args.out, args.cache, path, args.reference, repeats)
        audit(args.out, repeats)


if __name__ == '__main__':
    main()
