"""Random within-subject holdouts grouped by floor(test_time), never a predictor.

From the repository root, run python bench/voice_days.py --check --out results/days
to verify the Parkinsons source and rebuild split diagnostics. Repeating the
command verifies existing CSVs. Days are elapsed-time bins, not visit IDs.
"""
from argparse import ArgumentParser
import csv
from pathlib import Path

import numpy as np

from datasets import _source, load
from repeated import partition
from tune import save
from voice_prior import transform


def _times(cache):
    path = _source(cache, 'parkinsons_updrs.data')
    subject, time = np.loadtxt(path, delimiter=',', skiprows=1, usecols=(0, 3), unpack=True)
    return [time[subject == i] for i in range(1, 43)]


def load_days(cache):
    """Same row order as datasets.load('Parkinsons', cache)."""
    return [np.floor(t).astype(int) for t in _times(cache)]


def _indices(days, seed, by_day):
    rng = np.random.default_rng(seed)
    for d in days:
        if not by_day:
            # Match repeated.partition, including floating-point tie rounding.
            n = len(d)
            yield np.split(rng.permutation(n), [round(.7*n), round((.7+.2)*n)])
            continue
        groups = rng.permutation(np.unique(d))
        n = len(groups)
        first, second = round(.7*n), min(round(.9*n), n-2)
        if not 0 < first < second:
            raise ValueError('Insufficient distinct days for three splits')
        yield [np.flatnonzero(np.isin(d, ids)) for ids in np.split(groups, [first, second])]


def grouped(data, seed, days):
    """Split transformed acoustic rows by day, scaling only on training rows."""
    x, y = data
    for a, b, d in zip(x, y, days, strict=True):
        if len(a) != len(b) or d.shape != (len(a),) or not np.isfinite(d).all():
            raise ValueError('Misaligned subject rows')
    folds = list(_indices(days, seed, True))
    def parts(values):
        return [[v[f[k]] for v, f in zip(values, folds)] for k in range(3)]
    xx = parts(x)
    fit = np.vstack(xx[0])
    mu, sd = fit.mean(0), fit.std(0)
    sd[sd < 1e-10] = 1.
    xx = [[np.column_stack(((z-mu)/sd, np.ones(len(z)))) for z in block] for block in xx]
    return xx, parts(y)


def _record(label, seed, times, days):
    folds = list(_indices(days, seed, label == 'grouped'))
    counts = np.zeros(4, dtype=int)
    distinct = []
    for t, d, (a, b, c) in zip(times, days, folds, strict=True):
        if not np.array_equal(np.sort(np.r_[a, b, c]), np.arange(len(t))):
            raise ValueError('Lost or repeated row')
        counts += [np.isin(v[i], v[j]).sum() for v, i, j in
                   ((t, c, a), (d, c, a), (d, c, b), (d, b, a))]
        distinct.append(len(np.unique(d[c])))
    if label == 'grouped' and (counts.any() or min(distinct) < 2):
        raise ValueError('Invalid grouped split')
    n = [sum(map(len, part)) for part in zip(*folds)]
    return dict(batch=label, seed=seed, train=n[0], validation=n[1], test=n[2],
                test_time_in_train=counts[0], test_day_in_train=counts[1],
                test_day_in_validation=counts[2], validation_day_in_train=counts[3],
                min_test_days=min(distinct))


def check(cache, days):
    x, y = transform(load('Parkinsons', cache))
    seed = 1420270
    _, yy = partition(x, y, 'Parkinsons', 'MMTPL', seed)
    for j, folds in enumerate(_indices(days, seed, False)):
        for k, ids in enumerate(folds):
            np.testing.assert_array_equal(y[j][ids], yy[k][j])
    seed = 1430270
    xx, yy = grouped((x, y), seed, days)
    for j, (a, b, c) in enumerate(_indices(days, seed, True)):
        np.testing.assert_array_equal(y[j][c], yy[2][j])
        x[j][np.r_[b, c]] += 50
        y[j][np.r_[b, c]] += 50
    zx, zy = grouped((x, y), seed, days)
    for lhs, rhs in ((xx, zx), (yy, zy)):
        for old, new in zip(lhs[0], rhs[0], strict=True):
            np.testing.assert_array_equal(old, new)


def main():
    ap = ArgumentParser(description=__doc__)
    ap.add_argument('--cache', default='.cache')
    ap.add_argument('--out', type=Path, default=Path('results/days'))
    ap.add_argument('--check', action='store_true')
    args = ap.parse_args()
    times, days = _times(args.cache), load_days(args.cache)
    if args.check:
        check(args.cache, days)
    args.out.mkdir(parents=True, exist_ok=True)
    rows, summary = [], []
    old = [b+i for b in (1360270, 1370270, 1380270) for i in range(20)]
    for batch, seeds in [('v13', old), ('v14', range(1420270, 1420330)),
                         ('grouped', range(1430270, 1430290))]:
        block = [_record(batch, seed, times, days) for seed in seeds]
        rows.extend(block)
        totals = {k: sum(r[k] for r in block) for k in list(block[0])[2:-1]}
        summary.append(dict(batch=batch, splits=len(block), **totals,
                            min_test_days=min(r['min_test_days'] for r in block)))
    for name, data in [('splits', rows), ('summary', summary)]:
        path = args.out/(name+'.csv')
        if path.exists():
            with path.open(newline='') as f:
                if list(csv.DictReader(f)) != [{k: str(v) for k, v in r.items()} for r in data]:
                    raise ValueError('Inconsistent '+name)
        else:
            save(path, data)
    print('Verified subject-day coverage on', len(rows), 'splits.')


if __name__ == '__main__':
    main()
