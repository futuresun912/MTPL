"""Computer catalogue coverage diagnostic. See ratings11.md."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from audit_tuning import check, read
from ratings11 import ARMS, SEEDS, run, verify
from repeated import load, partition
from tune import save

BASES = (1180270, 1190270)
WIDTH = {'MTPL': 4, 'MMTPL': 2}


def blocks(raw, method, base):
    """Rotate a separate permutation for each student, checking all held-out rows."""
    x, y = raw
    n = WIDTH[method]
    ids = [np.arange(len(v)) for v in y]
    rng = np.random.default_rng(base)
    order = np.stack([rng.permutation(i) for i in ids])
    visits = np.zeros_like(order)
    for k in range(20//n):
        seed = base+k
        # Undo partition's permutation so it sees the desired order. It
        # still estimates the training means and scales anew on each fold.
        perm = np.random.default_rng(seed)
        desired = np.roll(order, k*n, axis=1)
        idx = [z[np.argsort(perm.permutation(i))] for z, i in zip(desired, ids, strict=True)]
        fold = tuple([v[j] for v, j in zip(part, idx, strict=True)] for part in raw)
        _, parts = partition(fold[0], idx, 'Computer', method, seed)
        actual = np.concatenate([np.stack(part) for part in parts], axis=1)
        np.testing.assert_array_equal(actual, desired)
        test = actual[:, -n:]
        visits[np.arange(len(y))[:, None], test] += 1
        yield seed, fold, test
    np.testing.assert_array_equal(visits, 1)


def benchmark(raw, method, base, folder):
    stem = f'oof_{method}_{base}'
    paths = [folder/(stem+suffix) for suffix in ('.csv', '_trials.csv', '_tasks.csv')]
    if any(path.exists() for path in paths):
        raise FileExistsError('Choose fresh output paths')
    folder.mkdir(parents=True, exist_ok=True)
    y = np.stack(raw[1])
    errors = {a: np.full_like(y, np.nan, dtype=float) for a in ARMS}
    trials, rows, tasks = [], [], []
    for seed, fold, test in blocks(raw, method, base):
        predictions = {}
        selected, trace = run(fold, method, seed, predictions=predictions)
        rows.extend(selected)
        trials.extend(trace)
        ids = np.arange(len(y))[:, None], test
        for arm in ARMS:
            errors[arm][ids] = y[ids]-predictions[arm]
        print(method, seed, flush=True)
    for arm in ARMS:
        e = errors[arm]
        check(np.isfinite(e).all(), 'Incomplete catalogue')
        for t, (error, target) in enumerate(zip(e, y, strict=True)):
            tasks.append(dict(method=method, repeat=base, arm=arm, task=t, n=len(error),
                              mse=np.mean(error**2), mae=np.mean(abs(error)),
                              variance=target.var(ddof=1)))
    for path, data in zip(paths, (rows, trials, tasks), strict=True):
        save(path, data)


def summarize(method, base, selected, tasks, common):
    """Check task aggregates against each other and the fold-level results."""
    check(len(tasks) == 190*len(ARMS), 'Incomplete task rows')
    arrays = {}
    for arm in ARMS:
        group = [r for r in tasks if r['arm'] == arm]
        check([int(r['task']) for r in group] == list(range(190)), 'Invalid task coverage')
        check(all(r['method'] == method and int(r['repeat']) == base and int(r['n']) == 20
                  for r in group), 'Invalid method, repetition or count')
        mse, mae, var = (np.array([float(r[k]) for r in group]) for k in ('mse', 'mae', 'variance'))
        check(np.isfinite([mse, mae, var]).all() and min(mse.min(), mae.min(), var.min()) >= 0
              and (mae*mae <= mse+1e-11).all(), 'Invalid student errors')
        np.testing.assert_array_equal(common.setdefault('variance', var), var)
        chosen = [r for (_, a), r in selected.items() if a == arm]
        np.testing.assert_allclose([mse.sum(), mae.mean()],
                                   [np.mean([float(r[k]) for r in chosen])
                                    for k in ('mse_all', 'mae')], rtol=1e-11)
        valid = var > 1e-15
        arrays[arm] = dict(rmse=np.sqrt(mse), mae=mae, nmse=mse[valid]/var[valid])
    for arm, scores in arrays.items():
        for k, values in scores.items():
            yield dict(method=method, repeat=base, arm=arm, metric=k, mean=values.mean(),
                       defined=len(values), undefined=190-len(values),
                       delta_v10=(values-arrays['v10'][k]).mean(),
                       wins_v10=int(np.sum(values < arrays['v10'][k])))


def audit(folder):
    common, out = {}, []
    for method in SEEDS:
        for base in BASES:
            stem = f'oof_{method}_{base}'
            tests, trace, tasks = (read(folder/(stem+suffix))
                                   for suffix in ('.csv', '_trials.csv', '_tasks.csv'))
            found = verify(method, base, tests, trace, size=20//WIDTH[method])
            out.extend(summarize(method, base, found, tasks, common))
    path = folder/'oof_summary.csv'
    if path.exists():
        check(read(path) == [{k: str(v) for k, v in r.items()} for r in out], 'Summary mismatch')
    else:
        save(path, out)
    for r in out:
        if r['arm'] == 'full':
            print(r['method'], r['repeat'], r['metric'], round(r['mean'], 7),
                  'delta', round(r['delta_v10'], 7), 'defined', r['defined'])


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=(*SEEDS, 'audit'))
    parser.add_argument('--cache', default='.cache')
    parser.add_argument('--out', type=Path, default=Path('results/ratings11'))
    args = parser.parse_args()
    if args.action == 'audit':
        audit(args.out)
    else:
        data = load('Computer', args.cache)
        for repeat in BASES:
            benchmark(data, args.action, repeat, args.out)
