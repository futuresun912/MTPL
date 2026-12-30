"""Check native Weber parity and time matched validation grids. See speed16.md."""
from argparse import ArgumentParser
import csv
from hashlib import sha256
import os
from pathlib import Path
from statistics import median
from time import process_time_ns
from unittest.mock import patch

from audit_tuning import check, read

# method, data source, width, number of validation predictions per trial, trials
CASES = (('MTPL', 'SARCOS', 22, 1400, 3),
         ('MMTPL', 'SARCOS_full', 22, 1400, 3),
         ('MMTPL', 'RF1', 65, 1600, 2))
FIRST, COUNT = 1612700, 8
ARMS = ('v15', 'v16')


def synthetic():
    """Exercise mixed SIMD lanes, tails, ties and intercept-only fallbacks."""
    import numpy as np
    from check_weber import scalar
    from fast_models import native_predict

    rng = np.random.default_rng(1612)
    for d in (1, 14, 17, 21, 22, 23, 64, 65, 66):
        for tail in range(4):
            # Eight eligible five-neighbor queries plus a scalar tail.
            counts = [5, 5, 6, 5, 5, 5, 5, 1, 5, 5, 5, 5] + [5]*tail
            owner = np.repeat(np.arange(len(counts)), counts)
            idx = np.arange(len(owner))
            theta = np.asfortranarray(rng.normal(size=(len(owner), d)))
            w = rng.uniform(.1, 1., size=len(owner))
            theta[owner == 0] = 0.
            theta[owner == 0, 0] = [-1., 0., 0., 0., 1.]
            w[owner == 0] = 1.
            theta[owner == 1] *= 1e-14
            theta[owner == 4, :-1] = 0.
            theta[owner == 5] = 1.
            theta[owner == 8] *= 1e4
            x = rng.normal(size=(len(counts), d*2))[:, ::2]
            q = x, owner, idx, w
            np.testing.assert_array_equal(native_predict(theta, q), scalar(theta, q))
            # No full groups even if all queries are eligible.
            take = owner < 2
            q = x[:2], owner[take], idx[take], w[take]
            np.testing.assert_array_equal(native_predict(theta, q), scalar(theta, q))
    print('Scalar reference checks passed.', flush=True)


def measure(fold, grid, labels, lib):
    """Include fitting, prediction, metrics and selection in the grid timer."""
    import numpy as np
    from fast_models import fit, metrics, native_predict

    predictions, scores = [], []
    predict_ns = 0
    with patch.dict(os.environ, MTPL_WEBER_LIB=lib):
        start = process_time_ns()
        for trial, initial in grid:
            theta, _ = fit(fold.g, trial.param, initial_pair=initial, rate=trial.rate)
            tick = process_time_ns()
            pred = native_predict(theta, fold.query)
            predict_ns += process_time_ns()-tick
            predictions.append(pred)
            scores.append(float(metrics(labels, pred+fold.offset)['rmse']))
        choice = int(np.argmin(scores))
        grid_ns = process_time_ns()-start
    pred = np.stack(predictions)
    check(np.isfinite(pred).all() and np.isfinite(scores).all(), 'Nonfinite output')
    raw = pred.tobytes()
    return raw, dict(predict_ns=predict_ns, grid_ns=grid_ns,
                     rmse='|'.join(map(str, scores)), choice=choice,
                     digest=sha256(raw).hexdigest())


def paired(raw, case, seed, libraries):
    from refine import Fold, trials
    from repeated import partition

    method, dataset, width, n, count = case
    name = dataset.removesuffix('_full')
    x, y = partition(*raw, name, method, seed, limit=1000)
    fold = Fold(x[0], y[0], x[1], name, method, False)
    grid = [(t, fold.initialize(t)[0]) for t in trials(name)]
    check((fold.g.d, len(fold.offset), len(grid)) == (width, n, count), 'Grid changed')
    order = ARMS if (seed-FIRST) % 2 == 0 else ARMS[::-1]
    row = dict(method=method, dataset=dataset, seed=seed, first=order[0])
    results = {}
    for arm in order:
        pred, values = measure(fold, grid, y[1], libraries[arm])
        results[arm] = pred, values['rmse'], values['choice']
        row.update({arm+'_'+k: v for k, v in values.items()})
    check(results['v15'] == results['v16'], f'Prediction or selection changed at {seed}')
    return row


def summarize(pairs):
    check(len(pairs) == len(CASES)*COUNT, 'Missing or extra pairs')
    summary = []
    for i, (method, dataset, width, n, count) in enumerate(CASES):
        group = pairs[i*COUNT:(i+1)*COUNT]
        for j, r in enumerate(group):
            check((r['method'], r['dataset'], int(r['seed']), r['first']) ==
                  (method, dataset, FIRST+j, ARMS[j % 2]), 'Unexpected pair or order')
            for field in ('digest', 'rmse', 'choice'):
                check(r['v15_'+field] == r['v16_'+field], 'Mismatched results')
            digest = r['v15_digest']
            check(len(digest) == 64 and len(bytes.fromhex(digest)) == 32, 'Bad digest')
            scores = list(map(float, r['v15_rmse'].split('|')))
            check(len(scores) == count and all(0 <= v < float('inf') for v in scores)
                  and int(r['v15_choice']) == scores.index(min(scores)), 'Bad selection')
            for arm in ARMS:
                check(0 < int(r[arm+'_predict_ns']) < int(r[arm+'_grid_ns']), 'Bad time')
        for scope in ('predict', 'grid'):
            old, new = ([int(r[f'{a}_{scope}_ns']) for r in group] for a in ARMS)
            summary.append(dict(method=method, dataset=dataset, scope=scope, pairs=COUNT,
                                width=width, queries=n, trials=count,
                                v15_s=median(old)/1e9, v16_s=median(new)/1e9,
                                speedup=median(old)/median(new),
                                wins=sum(b < a for a, b in zip(old, new))))
    return summary


def save(path, rows):
    with path.open('x', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def audit(folder):
    expected = summarize(read(folder/'pairs.csv'))
    check(read(folder/'summary.csv') == [{k: str(v) for k, v in r.items()} for r in expected],
          'Summary mismatch')
    for r in expected:
        print(r['method'], r['dataset'], r['scope'], round(r['speedup'], 3), r['wins'])


def main():
    ap = ArgumentParser(description=__doc__)
    ap.add_argument('--audit', type=Path)
    ap.add_argument('--reference', type=Path)
    ap.add_argument('--out', type=Path)
    ap.add_argument('--cache', default='.cache')
    args = ap.parse_args()
    if args.audit:
        audit(args.audit)
        return
    lib = os.environ.get('MTPL_WEBER_LIB')
    if not lib:
        ap.error('Set MTPL_WEBER_LIB')
    synthetic()
    if not args.reference and not args.out:
        return
    if not args.reference or not args.out or args.reference.samefile(lib):
        ap.error('Use a different --reference library and a fresh --out folder')
    from repeated import load
    args.out.mkdir(parents=True, exist_ok=True)
    if any((args.out/name).exists() for name in ('pairs.csv', 'summary.csv')):
        ap.error('Use a fresh --out folder')
    libraries = dict(v15=str(args.reference.resolve()), v16=lib)
    pairs = []
    for case in CASES:
        raw = load(case[1], args.cache)
        paired(raw, case, FIRST-1, libraries)  # discard the warm-up pair
        for seed in range(FIRST, FIRST+COUNT):
            pairs.append(paired(raw, case, seed, libraries))
            print(*case[:2], seed, flush=True)
    summary = summarize(pairs)
    save(args.out/'pairs.csv', pairs)
    save(args.out/'summary.csv', summary)
    audit(args.out)


if __name__ == '__main__':
    main()
