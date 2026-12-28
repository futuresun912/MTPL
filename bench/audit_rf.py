"""Verify paired RF1 studies and summarize them alongside ordinary warm-up."""
import argparse
from collections import defaultdict
import csv
from pathlib import Path

import numpy as np


def read(path):
    with path.open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError(f'No records in {path}')
    return rows


def audit(folder, starts, repeats=10, extra=4):
    expected = {s + k for s in starts for k in range(repeats)}
    if not expected or len(expected) != repeats * len(starts):
        raise ValueError('Provide nonempty, nonoverlapping batches')
    studies = defaultdict(list)
    for name, guarded in [('MMTPL_RF1', False), ('rf_guard', True)]:
        for path in sorted(folder.glob(name + '_[0-9]*.csv')):
            if path.stem.endswith('_trials'):
                continue
            trial_rows = read(path.with_name(path.stem + '_trials.csv'))
            trials = defaultdict(list)
            for t in trial_rows:
                trial_key = int(t['seed']), t.get('mode', 'ordinary')
                if (not np.isfinite([float(t[k]) for k in ('initial', 'final')]).all()
                        or float(t['final']) > float(t['initial'])):
                    raise ValueError(f'Invalid objective {trial_key}')
                if guarded:
                    score = float(t['val_rmse']) + float(t['weight'])*np.sqrt(float(t['val_nmse']))
                    np.testing.assert_allclose(float(t['score']), score, rtol=1e-12)
                trials[trial_key].append(t)
            observed = set()
            for row in read(path):
                seed = int(row['seed'])
                mode = row['mode'] if guarded else row['stage']
                key = seed, row.get('mode', 'ordinary')
                group = trials[key]
                observed.add(key)
                if [int(t['trial']) for t in group] != list(range(4+extra)):
                    raise ValueError(f'Incomplete trial sequence {key}')
                field = 'score' if guarded else 'validation'
                limit = {'v2': 2, 'warm': 4}.get(mode, len(group))
                scores = np.array([float(t[field]) for t in group[:limit]])
                if not np.isfinite(scores).all() or int(row['trial']) != np.argmin(scores):
                    raise ValueError(f'Invalid selection {seed} {mode}')
                winner = group[int(row['trial'])]
                for col in winner.keys() - {'stage'}:
                    if row[col] != winner[col]:
                        raise ValueError(f'Inconsistent {col} in {path}, {seed} {mode}')
                if not np.isfinite([float(row[k]) for k in ('rmse', 'nmse', 'mae')]).all():
                    raise ValueError(f'Nonfinite error {seed} {mode}')
                if guarded:
                    mean = np.mean([float(row[f'nmse_{i+1}']) for i in range(8)])
                    np.testing.assert_allclose(mean, float(row['nmse']), rtol=1e-12)
                if int(row['undefined']) or [int(row[k]) for k in ('n_train', 'n_val', 'n_test')] != [6388,1824,913]:
                    raise ValueError(f'Invalid RF1 partitions or coverage {key}')
                studies[seed, mode].append(row)
            if observed != trials.keys():
                raise ValueError(f'Unmatched trials in {path}')
    modes = ['v2', 'warm', 'optuna', 'full', 'local']
    if set(studies) != {(s, m) for s in expected for m in modes} or any(
            len(records) != 1 for records in studies.values()):
        raise ValueError('Missing, duplicate or unexpected seed/mode entries')

    result = []
    batches = [(str(s), list(range(s, s + repeats))) for s in starts]
    for batch, seeds in batches + [('all', sorted(expected))]:
        for metric in ('rmse', 'nmse', 'mae'):
            values = {m: np.array([float(studies[s,m][0][metric]) for s in seeds]) for m in modes}
            for m in modes:
                v = values[m]
                changes = {}
                for baseline in ('optuna', 'local'):
                    diff = v-values[baseline]
                    changes['delta_vs_'+baseline] = diff.mean()
                    changes['wins_vs_'+baseline] = int((diff < 0).sum())
                result.append(dict(batch=batch, n=len(v), mode=m, metric=metric, mean=v.mean(),
                                   sd=v.std(ddof=1) if len(v)>1 else '',
                                   median=np.median(v), worst=v.max(), **changes))
    return result


def tail_counts(cache, starts, repeats):
    """Describe extreme target locations after selection, without exclusions."""
    from datasets import load
    _, ys = load('RF1', cache)
    y = np.column_stack(ys)
    for start in starts:
        for seed in range(start, start + repeats):
            idx = np.random.default_rng(seed).permutation(len(y))
            train, val, test = np.split(y[idx], [6388, 8212])
            lo, hi = np.quantile(train, [.002, .998], axis=0)
            def count(z):
                return np.count_nonzero((z < 2*lo-hi) | (z > 2*hi-lo))
            yield dict(seed=seed, extreme_train=count(train),
                       extreme_validation=count(val), extreme_test=count(test),
                       train_peak_task2=train[:, 1].max(), test_peak_task2=test[:, 1].max())


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('folder', type=Path)
    ap.add_argument('--starts', type=int, nargs='+', default=[60270,70270,100270])
    ap.add_argument('--repeats', type=int, default=10)
    ap.add_argument('--extra', type=int, default=4)
    ap.add_argument('--cache', help='Also describe extreme target locations in rf_tails.csv')
    args = ap.parse_args()
    rows = audit(args.folder, args.starts, args.repeats, args.extra)
    out = args.folder / 'rf_summary.csv'
    with out.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    print(f'Wrote {len(rows)} rows to {out}')
    if args.cache:
        tails = list(tail_counts(args.cache, args.starts, args.repeats))
        with (args.folder / 'rf_tails.csv').open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=tails[0])
            writer.writeheader()
            writer.writerows(tails)


if __name__ == '__main__':
    main()
