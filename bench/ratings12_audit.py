"""Check matched validation grids, score coverage, and held-out isolation."""
from argparse import ArgumentParser
from pathlib import Path
from statistics import mean, stdev

import numpy as np

from audit_tuning import check, read
from ratings11 import METRICS, candidates, profile, run as reference, verify_loss
from ratings11_oof import WIDTH
from ratings12 import ARMS, BASE, LOSS, METHODS, REPEATS, RUNS, inner, run
from repeated import load, partition
from tune import save


def valid_loss(row, prefix=''):
    # Both calibrations apply the same joint objective safeguard.
    verify_loss(dict(row, arm='full') if row['arm'] == 'v11' else row, prefix)


def verify(method, base, tests, trace):
    """Validate both ordinary and rotated test splits."""
    n = RUNS if base == BASE else 20//WIDTH[method]
    options = candidates(method)
    train = 2280 if method == 'MTPL' else 2660
    fit_n, test_n = 3800-190*WIDTH[method], 190*WIDTH[method]
    if method == 'MMTPL':
        fit_n = train
    check(len(options) == 14 and len(tests) == n*len(ARMS) and
          len(trace) == 14*len(tests), 'Incomplete batch')
    expected = ((s, i, arm) for s in range(base, base+n) for i in range(14) for arm in ARMS)
    best, starts, old = {}, {}, {}
    for row, (seed, i, arm) in zip(trace, expected, strict=True):
        check(row['method'] == method and int(row['n_train']) == train and
              (int(row['seed']), int(row['trial']), row['arm']) == (seed, i, arm), 'Wrong trial')
        settings = profile(method, options[i])
        check(set(row) == {'method', 'seed', 'arm', 'trial', 'n_train', 'validation',
                           *LOSS, *settings}, 'Unexpected trial columns')
        check(all(float(row[k]) == v for k, v in settings.items()), 'Invalid grid')
        check(starts.setdefault((seed, i), row['initial']) == row['initial'], 'Start mismatch')
        valid_loss(row)
        if arm == 'v10':
            old[seed, i] = row['final']
        if float(row['fraction']) == 0:
            check(old[seed, i] == row['final'], 'Invalid fallback')
        score = float(row['validation'])
        check(0 <= score < np.inf, 'Invalid validation RMSE')
        key = seed, arm
        if key not in best or score < float(best[key]['validation']):
            best[key] = row

    selected, coverage = {}, {}
    for row in tests:
        key = seed, arm = int(row['seed']), row['arm']
        check(key in best and key not in selected, 'Duplicate or unknown test row')
        check(all(row[k] == v for k, v in best[key].items()), 'Incorrect validation choice')
        check((int(row['n_fit']), int(row['n_test'])) == (fit_n, test_n), 'Unexpected split')
        valid_loss(row, 'fit_')
        if method == 'MMTPL':
            check(all(row['fit_'+k] == row[k] for k in LOSS), 'Unexpected refit')
        check(all(0 <= float(row[k]) < np.inf for k in METRICS), 'Invalid test result')
        missing, var = int(row['undefined']), float(row['variance'])
        check(coverage.setdefault(seed, (missing, var)) == (missing, var) and
              0 <= missing < 190 and 0 < var < np.inf, 'Inconsistent NMSE coverage')
        omitted, total = float(row['mse_omitted']), float(row['mse_all'])
        check(0 <= omitted <= total and (missing or omitted == 0.) and
              float(row['pooled']) == total/var, 'Incorrect pooled error')
        check(float(row['mae']) <= float(row['rmse'])+1e-12 <=
              np.sqrt(total/190)+2e-12, 'Impossible errors')
        selected[key] = row
    return selected


def contrasts(arrays, arm, metric):
    out = {}
    for a in ARMS[:2]:
        d = np.subtract(arrays[arm][metric], arrays[a][metric])
        out['delta_'+a], out['wins_'+a] = d.mean(), int((d < 0).sum())
    return out


def ordinary(method, selected):
    grouped = {a: [selected[s, a] for s in range(BASE, BASE+RUNS)] for a in ARMS}
    arrays = {a: {k: [float(r[k]) for r in group] for k in METRICS}
              for a, group in grouped.items()}
    for arm in ARMS:
        for k, scores in arrays[arm].items():
            missing = sum(int(r['undefined']) for r in grouped[arm]) if k == 'nmse' else 0
            yield dict(method=method, arm=arm, metric=k, n=RUNS, mean=mean(scores),
                       sd=stdev(scores), tasks=190*RUNS, undefined=missing,
                       **contrasts(arrays, arm, k))


def aggregate(method, base, selected, tasks, common):
    """Reconstruct held-out errors after pooling every student's 20 OOF predictions."""
    check(len(tasks) == 190*len(ARMS), 'Incomplete student coverage')
    arrays = {}
    for arm in ARMS:
        rows = [r for r in tasks if r['arm'] == arm]
        check([int(r['task']) for r in rows] == list(range(190)), 'Invalid student order')
        check(all(r['method'] == method and int(r['repeat']) == base and int(r['n']) == 20
                  for r in rows), 'Invalid method, repetition or count')
        mse, mae, var = (np.array([float(r[k]) for r in rows]) for k in ('mse', 'mae', 'variance'))
        check(np.isfinite([mse, mae, var]).all() and min(mse.min(), mae.min(), var.min()) >= 0
              and (mae*mae <= mse+1e-11).all(), 'Invalid student errors')
        np.testing.assert_array_equal(common.setdefault('variance', var), var)
        chosen = [r for (_, a), r in selected.items() if a == arm]
        np.testing.assert_allclose([mse.sum(), mae.mean()],
                                   [np.mean([float(r[k]) for r in chosen])
                                    for k in ('mse_all', 'mae')], rtol=1e-11)
        valid = var > 1e-15
        check(valid.any(), 'All variances are zero')
        arrays[arm] = dict(rmse=np.sqrt(mse), nmse=mse[valid]/var[valid], mae=mae,
                           pooled=mse/var.mean())
    for arm, scores in arrays.items():
        for k, values in scores.items():
            yield dict(method=method, repeat=base, arm=arm, metric=k, mean=values.mean(),
                       defined=len(values), undefined=190-len(values),
                       **contrasts(arrays, arm, k))


def audit(folder):
    common, summary, oof = {}, [], []
    for method in METHODS:
        for base in (BASE, *REPEATS):
            stem = ('' if base == BASE else 'oof_')+f'{method}_{base}'
            tests, trace = (read(folder/(stem+k)) for k in ('.csv', '_trials.csv'))
            selected = verify(method, base, tests, trace)
            if base == BASE:
                summary.extend(ordinary(method, selected))
            else:
                tasks = read(folder/(stem+'_tasks.csv'))
                oof.extend(aggregate(method, base, selected, tasks, common))
    for filename, rows in [('summary.csv', summary), ('oof_summary.csv', oof)]:
        path = folder/filename
        if path.exists():
            check(read(path) == [{k: str(v) for k, v in r.items()} for r in rows],
                  'Summary mismatch')
        else:
            save(path, rows)
        for r in rows:
            if r['arm'] == 'full':
                print(r['method'], r.get('repeat', 'ordinary'), r['metric'], round(r['mean'], 7),
                      'delta vs v10, v11', *(round(float(r['delta_'+a]), 7) for a in ARMS[:2]))


def check_models(cache, quick=False):
    """Verify masking, full test-label perturbation and v10/v11 compatibility."""
    raw = load('Computer', cache)
    for method in METHODS:
        seed = BASE
        x, y = partition(*raw, 'Computer', method, seed)
        train, target = np.stack(x[0]), np.stack(y[0])
        held = np.array_split(np.arange(target.shape[1]), 4)[0]
        other = target.copy()
        other[:, held] += 100.
        a, r = inner(train, target, method, held)
        b, s = inner(train, other, method, held)
        np.testing.assert_array_equal(a, b)
        np.testing.assert_allclose(s-r, 100., atol=1e-12)
        if quick:
            print(method, 'inner mask verified')
            continue
        old, log = reference(raw, method, seed)
        rows, trace = run(raw, method, seed)
        for expected, actual in [(old, rows), (log, trace)]:
            for arm, previous in [('v10', 'v10'), ('v11', 'full')]:
                check([dict(w, arm=arm) for w in expected if w['arm'] == previous] ==
                      [w for w in actual if w['arm'] == arm], 'v11 compatibility error')
        ids = [np.arange(len(v)) for v in raw[1]]
        _, folds = partition(raw[0], ids, 'Computer', method, seed)
        labels = [v.astype(float, copy=True) for v in raw[1]]
        for v, idx in zip(labels, folds[2], strict=True):
            v[idx] += 100.
        other, shifted = run((raw[0], labels), method, seed)
        check(trace == shifted, 'Test labels changed validation')
        for a, b in zip(rows, other, strict=True):
            check(all(a[k] == b[k] for k in (*trace[0], *('fit_'+k for k in LOSS))),
                  'Test labels changed final fit')
            check(b['rmse'] > a['rmse']+80, 'Test response shift undetected')
        print(method, 'inner masking, v10 and v11 parity, test isolation passed.', flush=True)


if __name__ == '__main__':
    ap = ArgumentParser(description=__doc__)
    ap.add_argument('--out', type=Path, default=Path('results/ratings12'))
    ap.add_argument('--cache', default='.cache')
    flags = ap.add_mutually_exclusive_group()
    flags.add_argument('--check', action='store_true')
    flags.add_argument('--mask-only', action='store_true')
    args = ap.parse_args()
    if args.check or args.mask_only:
        check_models(args.cache, args.mask_only)
    else:
        audit(args.out)
