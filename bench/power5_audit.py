"""Replay matched power selections and compare with the previous protocol."""
import argparse
import csv
from pathlib import Path

import numpy as np

from audit_half import POLICIES, POWERS, audit, group, read
from power5 import RATE, SIZES, STRENGTHS


def check_control(trials, rows):
    """Check both the raw start at the fitted winner and a separate winner."""
    validation, test, scores = {}, {}, {}
    for r in trials:
        trial, p, j = int(r['trial']), float(r['p']), int(r['profile'])
        if (j != trial//2 or float(r['strength']) != STRENGTHS[trial%2]
                or float(r['rate']) != RATE or not 0 <= float(r['val_start']) < np.inf):
            raise ValueError('Bad profile, strength, rate or start validation RMSE')
        if p == 1 and float(r['fusion']) != float(r['strength']):
            raise ValueError('Incorrect unit graph scale')
        if not 0 < float(r['fusion']) < np.inf:
            raise ValueError('Nonpositive or nonfinite graph scale')
        v = float(r['val_start'])
        if validation.setdefault(j, v) != v:
            raise ValueError('Inconsistent validation score for shared start')
    best = int(np.argmin([validation[0], validation[1]]))
    for r in rows:
        if best != int(r['selected_start']):
            raise ValueError('Wrong independent start-only control')
        for j, name in ((best, 'selected_start_rmse'), (int(r['profile']), 'start_rmse')):
            err = float(r[name])
            if not 0 <= err < np.inf or test.setdefault(j, err) != err:
                raise ValueError('Inconsistent held-out control')
        key = int(r['trial']), float(r['p'])
        if scores.setdefault(key, r['test_rmse']) != r['test_rmse']:
            raise ValueError('Inconsistent reused test result')


def save(path, rows):
    with path.open('w', newline='') as out:
        writer = csv.DictWriter(out, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def compare(folder, names, seed, repeats, references):
    summaries = {'v4': [], 'v5': []}
    output = []
    for name in names:
        blocks = {}
        for version, summary in summaries.items():
            base = folder/version
            summary.extend(audit(base, name, seed, repeats, SIZES, references))
            blocks[version] = group(read(base/f'{name}_{seed}.csv'))
        trials = group(read(folder/'v5'/f'{name}_{seed}_trials.csv'))
        for key, rows in blocks['v5'].items():
            check_control(trials[key], rows)
            for r in rows + blocks['v4'][key]:
                if tuple(int(r[k]) for k in ('outer','inner','nval','ntest')) != (4,2,200,200):
                    raise ValueError('Inconsistent fitting budget or holdout counts')
        for n in SIZES:
            keys = [(name, n, s) for s in range(seed, seed+repeats)]
            for policy in POLICIES:
                for p in POWERS:
                    def scores(version, field):
                        return np.array([float(r[field]) for key in keys for r in blocks[version][key]
                                         if r['policy'] == policy and float(r['p']) == p])
                    fitted = scores('v5', 'test_rmse')
                    row = dict(dataset=name, ntrain=n, policy=policy, p=p,
                               repeats=repeats, v5=fitted.mean())
                    for label, version, field in [('v4','v4','test_rmse'),
                                                  ('own','v5','start_rmse'),
                                                  ('selected','v5','selected_start_rmse')]:
                        reference = scores(version, field)
                        diff = fitted-reference
                        row[label] = reference.mean()
                        row['delta_'+label] = diff.mean()
                        row['sd_delta_'+label] = diff.std(ddof=1) if repeats > 1 else None
                        row['wins_'+label] = (diff < 0).sum()
                    output.append(row)
    for version, rows in summaries.items():
        save(folder/version/'half_summary.csv', rows)
    save(folder/'comparison.csv', output)
    return output


def synthetic(path, seed, repeats):
    """Verify all synthetic trials before pooling boundary and test metrics."""
    from power5_synthetic import GRID, NOISE, SIGNALS
    source = read(path/'synthetic.csv')
    trace = {(r['kind'], float(r['noise']), int(r['seed']), float(r['strength']), float(r['p'])): r
             for r in source}
    seeds = range(seed, seed+repeats)
    expected = {(kind, sigma, s, a, p) for kind in SIGNALS for sigma in NOISE
                for s in seeds for a in GRID for p in POWERS}
    if len(source) != len(trace) or set(trace) != expected:
        raise ValueError('Unexpected synthetic trial coverage')
    output = []
    for kind in SIGNALS:
        for sigma in NOISE:
            best = {}
            for s in seeds:
                for p in POWERS:
                    rows = [trace[kind,sigma,s,a,p] for a in GRID]
                    chosen = min(rows, key=lambda r: float(r['val_rmse']))
                    best[s,p] = chosen
                    for a, r in zip(GRID, rows, strict=True):
                        if (int(r['selected']) != int(r is chosen)
                                or bool(r['test_rmse']) != (r is chosen)):
                            raise ValueError('Synthetic selection disagrees with validation')
                        for k in ('ap', 'start_ap', 'boundary_rate', 'within_ratio', 'between_ratio'):
                            if bool(r[k]) != (kind == 'step'):
                                raise ValueError('Boundary metrics require a step signal')
                        if not 0 <= float(r['final']) <= float(r['initial']) < np.inf:
                            raise ValueError('Invalid synthetic objective')
                        for k in ('val_rmse', 'start_rmse', 'test_rmse', 'ap', 'start_ap',
                                  'boundary_rate', 'within_ratio', 'between_ratio'):
                            if r[k] and not 0 <= float(r[k]) < np.inf:
                                raise ValueError('Invalid synthetic score')
                        np.testing.assert_allclose(float(r['initial']),
                                                   float(trace[kind,sigma,s,a,1.]['initial']), rtol=1e-10)
            # Same-strength rows describe training geometry only. The held-out
            # RMSE comparison uses the two frozen validation winners.
            for strength in (None, *GRID) if kind == 'step' else (None,):
                summary = dict(kind=kind, noise=sigma, repeats=repeats,
                               strength='selected' if strength is None else strength)
                for key, higher in [('test_rmse', False), ('start_rmse', False), ('ap', True),
                                    ('start_ap', True), ('boundary_rate', True),
                                    ('within_ratio', False), ('between_ratio', True)]:
                    values = []
                    for p in POWERS:
                        rows = [best[s,p] if strength is None else trace[kind,sigma,s,strength,p]
                                for s in seeds]
                        if not rows[0][key] or (strength is not None and key == 'test_rmse'):
                            continue
                        values.append(np.array([float(r[key]) for r in rows]))
                    if key in ('start_rmse', 'start_ap', 'boundary_rate'):
                        if values:
                            np.testing.assert_array_equal(*values)
                        summary[key] = values[0].mean() if values else None
                    else:
                        for i, label in enumerate(('p1', 'p05')):
                            summary[key+'_'+label] = values[i].mean() if values else None
                        delta = values[1]-values[0] if values else None
                        summary[key+'_sd_delta'] = (delta.std(ddof=1)
                                                    if values and repeats > 1 else None)
                        summary[key+'_p05_wins'] = (int((delta > 0 if higher else delta < 0).sum())
                                                    if values else None)
                output.append(summary)
    save(path/'synthetic_summary.csv', output)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('--seed', type=int, default=210270)
    parser.add_argument('--repeats', type=int, default=10)
    parser.add_argument('--reference', type=Path)
    parser.add_argument('--synthetic', action='store_true', help='Also audit the synthetic study')
    parser.add_argument('--toy-seed', type=int, default=220270)
    parser.add_argument('--toy-repeats', type=int, default=20)
    args = parser.parse_args()
    if args.repeats < 1 or args.seed < 0:
        parser.error('Need positive repeats and a nonnegative seed')
    ref = {(r['dataset'], int(r['ntrain'])): r for r in read(args.reference)} if args.reference else {}
    rows = compare(args.folder, ('SARCOS', 'RF1'), args.seed, args.repeats, ref)
    print('Checked', len(rows)*args.repeats//4, 'matched splits across both protocols.')
    if args.synthetic:
        if args.toy_repeats < 1 or args.toy_seed < 0:
            parser.error('Need positive synthetic repeats and a nonnegative seed')
        synthetic(args.folder, args.toy_seed, args.toy_repeats)
        print('Checked', args.toy_repeats, 'synthetic seeds.')


if __name__ == '__main__':
    main()
