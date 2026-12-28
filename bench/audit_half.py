"""Audit paired exponents and report differences after selection.

Run python bench/audit_half.py results/half [--reference results/pr_table4.csv].
"""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

POWERS = (1., .5)
POLICIES = ('independent', 'joint')
SIZES = (100, 200, 300, 500, 800, 1200, 1800)


def read(path):
    with path.open(newline='') as src:
        return list(csv.DictReader(src))


def group(rows):
    blocks = defaultdict(list)
    for row in rows:
        blocks[row['dataset'], int(row['ntrain']), int(row['seed'])].append(row)
    return blocks


def check(trials, results):
    if len(trials) != 8 or len(results) != 4:
        raise ValueError('Incomplete study')
    expected = {(j, p) for j in range(4) for p in POWERS}
    trace = {(int(r['trial']), float(r['p'])): r for r in trials}
    pairs = {(r['policy'], float(r['p'])): r for r in results}
    if set(trace) != expected or set(pairs) != {(k, p) for k in POLICIES for p in POWERS}:
        raise ValueError('Missing or duplicate trial')
    scores = np.array([[float(trace[j,p]['val_rmse']) for p in POWERS] for j in range(4)])
    for j in range(4):
        a, b = trace[j,1.], trace[j,.5]
        for key in ('init', 'width', 'reg', 'strength', 'factor', 'l1', 'ridge',
                    'local', 'outer', 'inner', 'smooth', 'start_median_edge', 'start_mean_edge'):
            if a[key] != b[key]:
                raise ValueError(f'Mismatched {key} for trial {j}')
        np.testing.assert_allclose(float(a['initial']), float(b['initial']), rtol=1e-10)
        for trial in (a, b):
            if not 0 <= float(trial['final']) <= float(trial['initial']) < np.inf:
                raise ValueError('Invalid objective descent')
    if not np.isfinite(scores).all():
        raise ValueError('Invalid validation RMSE')
    common = scores.mean(1).argmin()
    for k, p in enumerate(POWERS):
        for policy, index in zip(POLICIES, (scores[:, k].argmin(), common)):
            row = pairs[policy,p]
            if any(row[key] != v for key, v in trace[index,p].items()):
                raise ValueError('Selection disagrees with validation trace')
            for key in ('test_rmse', 'start_rmse'):
                if not 0 <= float(row[key]) < np.inf:
                    raise ValueError(f'Invalid {key}')
    return pairs


def audit(folder, name, seed, repeats, sizes, references):
    base = folder/f'{name}_{seed}.csv'
    trials = group(read(base.with_name(base.stem+'_trials.csv')))
    results = group(read(base))
    expected = {(name, n, s) for n in sizes for s in range(seed, seed+repeats)}
    if set(results) != expected or set(trials) != expected:
        raise ValueError(f'Unexpected dataset, seed or size coverage in {name}')
    rows = []
    for n in sizes:
        keys = [(name, n, s) for s in range(seed, seed+repeats)]
        pairs = [check(trials[key], results[key]) for key in keys]
        for policy in POLICIES:
            row = dict(dataset=name, ntrain=n, policy=policy, repeats=repeats)
            scores = []
            for p, label in zip(POWERS, ('p1', 'p05')):
                rmse = np.array([float(pair[policy,p]['test_rmse']) for pair in pairs])
                start = np.array([float(pair[policy,p]['start_rmse']) for pair in pairs])
                scores.append(rmse)
                row['rmse_'+label] = rmse.mean()
                row['sd_'+label] = rmse.std(ddof=1) if repeats > 1 else None
                row['start_'+label] = start.mean()
                row['wins_vs_start_'+label] = (rmse < start).sum()
                if references:
                    target = float(references[name,n]['rmse_'+label])
                    row['paper_'+label] = target
                    row['gap_'+label] = rmse.mean()-target
            delta = scores[1]-scores[0]
            row.update(mean_p05_minus_p1=delta.mean(), median_p05_minus_p1=np.median(delta),
                       sd_paired_diff=delta.std(ddof=1) if repeats > 1 else None,
                       p05_wins=(delta < 0).sum(), ties=(delta == 0).sum())
            if 'short_ratio' in pairs[0][policy, 1.]:
                for stat, op in [('short_ratio', np.less), ('long_ratio', np.greater)]:
                    values = np.array([[float(pair[policy,p][stat]) if pair[policy,p][stat]
                                        else np.nan for p in POWERS] for pair in pairs])
                    mask = np.isfinite(values).all(1)
                    row[stat+'_pairs'] = mask.sum()
                    row[stat+'_p1'] = values[mask,0].mean() if mask.any() else None
                    row[stat+'_p05'] = values[mask,1].mean() if mask.any() else None
                    row[stat+'_p05_expected_direction'] = op(values[mask,1], values[mask,0]).sum()
            rows.append(row)
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('folder', type=Path)
    ap.add_argument('--names', choices=('SARCOS', 'RF1'), nargs='+', default=['SARCOS', 'RF1'])
    ap.add_argument('--reference', type=Path)
    ap.add_argument('--seed', type=int, default=100270)
    ap.add_argument('--repeats', type=int, default=10)
    ap.add_argument('--sizes', type=int, nargs='+', default=SIZES)
    a = ap.parse_args()
    if (a.repeats < 1 or len(a.sizes) != len(set(a.sizes))
            or len(a.names) != len(set(a.names))):
        ap.error('Require positive repeats, unique sizes and dataset names')
    refs = {(r['dataset'], int(r['ntrain'])): r for r in read(a.reference)} if a.reference else {}
    rows = []
    for name in a.names:
        rows.extend(audit(a.folder, name, a.seed, a.repeats, a.sizes, refs))
    with (a.folder/'half_summary.csv').open('w', newline='') as out:
        writer = csv.DictWriter(out, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    print(f'Audited {len(rows)*a.repeats//2} matched splits')


if __name__ == '__main__':
    main()
