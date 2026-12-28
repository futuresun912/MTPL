"""Check validation decisions, matched penalties and held-out controls."""
import argparse
from pathlib import Path

import numpy as np

from audit_half import POLICIES, POWERS, check, group, read
from audit_power8 import verify as previous
from power5_audit import save
from power9 import NAMES, RATE, SEEDS, SIZES, STRENGTHS, WARM, run, settings


def verify(trials, rows):
    if len(trials) != 16 or len(rows) != 8:
        raise ValueError('Missing trials or selections')
    name, n = trials[0]['dataset'], int(trials[0]['ntrain'])
    configs = list(settings(name, n))
    scores, starts, matches, choices = {}, {}, {}, {}
    energy = float(trials[0]['energy'])
    if not 0 < energy < np.inf:
        raise ValueError('Nonpositive response energy')
    for mode, warm in WARM.items():
        log = [t for t in trials if t['mode'] == mode]
        selected = [r for r in rows if r['mode'] == mode]
        choices[mode] = check(log, selected)
        for t in log:
            trial, power = int(t['trial']), float(t['p'])
            profile = trial//2
            kind, b, width, reg = configs[profile]
            expected = dict(init=kind, profile=profile, ridge=b.ridge, width=width, reg=reg,
                            local=b.local, strength=STRENGTHS[trial%2], l1=b.l1, factor=b.factor,
                            rate=RATE, energy=energy, smooth=b.smooth, warm=warm, nval=200,
                            ntest=200, outer=4-warm, inner=2)
            if any(str(t[k]) != str(v) for k, v in expected.items()):
                raise ValueError('Invalid training profile or budget')
            if {'test_rmse','start_rmse','policy','selected_start_rmse','selected_start'} & t.keys():
                raise ValueError('Test or decision fields in validation trace')
            h = np.array(t['history'].split(), dtype=float)
            steps, target, best = (int(t[k]) for k in ('steps','target_steps','warm_best'))
            if (not 0 <= target <= 4-warm or not 0 <= steps-target <= best <= warm
                    or (steps == target) != (best == 0)
                    or len(h) != steps+1 or not np.isfinite(h).all() or np.any(np.diff(h) > 0)
                    or h[0] != float(t['initial']) or h[-1] != float(t['final'])):
                raise ValueError('Invalid target trajectory')
            if not all(0 <= float(t[k]) < np.inf for k in ('short_ratio','long_ratio')):
                raise ValueError('Invalid local edge length ratio')
            norm = float(t['norm'])
            if not 0 < norm < np.inf or float(t['fusion']) != STRENGTHS[trial%2]*energy/norm:
                raise ValueError('Bad fusion normalization')
            val = float(t['val_start'])
            if (not 0 <= val < np.inf or starts.setdefault(profile, val) != val
                    or float(t['val_rmse']) < 0):
                raise ValueError('Inconsistent validation score')
            key = trial, power
            shared = tuple(t[k] for k in ('initial','norm','start_mean_edge','start_median_edge'))
            if matches.setdefault(key, shared) != shared:
                raise ValueError('Different starts across schedules')
        for r in selected:
            idx = int(np.argmin([starts[0], starts[1]]))
            if int(r['selected_start']) != idx:
                raise ValueError('Invalid raw selection')
            for key, col in [((mode, int(r['trial']), float(r['p'])), 'test_rmse'),
                             (idx, 'selected_start_rmse'), (int(r['profile']), 'start_rmse')]:
                value = float(r[col])
                if not 0 <= value < np.inf or scores.setdefault(key, value) != value:
                    raise ValueError('Inconsistent reused test score')
    return choices


def summarize(name, n, policy, blocks):
    def values(mode, p, field='test_rmse'):
        return np.array([float(b[mode][policy,p][field]) for b in blocks])

    def stats(label, x):
        return {label: x.mean(), label+'_sd': x.std(ddof=1), label+'_wins': (x < 0).sum(),
                label+'_ties': (x == 0).sum()}

    for mode in ('previous','secant','balanced',*WARM):
        one, half = [values(mode, p) for p in POWERS]
        start = values(mode, 1., 'selected_start_rmse')
        row = dict(dataset=name, ntrain=n, policy=policy, mode=mode, repeats=len(blocks),
                   rmse_p1=one.mean(), rmse_p05=half.mean(), selected_start=start.mean())
        row.update(stats('p05_minus_p1', half-one))
        for p, label in zip(POWERS, ('p1','p05'), strict=True):
            v = values(mode, p)
            row[label+'_sd'] = v.std(ddof=1)
            row.update(stats(label+'_minus_start', v-start))
            row.update(stats(label+'_minus_own', v-values(mode, p, 'start_rmse')))
            for ref in ('previous','secant','direct'):
                row.update(stats(label+'_minus_'+ref, v-values(ref, p)))
        for field, sign in [('short_ratio', -1), ('long_ratio', 1)]:
            key = field+'_expected'
            row[key] = ''
            if mode in WARM and policy == 'joint':
                diff = values(mode, .5, field)-values(mode, 1., field)
                row[key] = int((sign*diff > 0).sum())
        yield row


def audit(folder):
    summary = []
    for name in NAMES:
        keys = {(name, n, seed) for n in SIZES for seed in SEEDS}
        blocks = {k: {} for k in keys}
        for version in ('v5','v8','v9'):
            rows, logs = (group(read(folder/f'{name}_{version}{suffix}.csv'))
                          for suffix in ('','_trials'))
            if set(rows) != keys or set(logs) != keys:
                raise ValueError('Unexpected dataset, sample size or seed')
            for k in keys:
                block = (verify(logs[k], rows[k]) if version == 'v9' else
                         previous(logs[k], rows[k], previous=version == 'v5'))
                blocks[k].update(block)
        for n in SIZES:
            data = [blocks[name,n,s] for s in SEEDS]
            for policy in POLICIES:
                summary.extend(summarize(name, n, policy, data))
    path = folder/'summary.csv'
    if path.exists():
        for a, b in zip(read(path), summary, strict=True):
            if a != {k: str(v) for k, v in b.items()}:
                raise ValueError('Summary differs from records')
    else:
        save(path, summary)
    print('Verified 80 paired splits, 3,200 trials and 80 summary rows.')


def check_toy():
    rng = np.random.default_rng(93)
    x, y = rng.normal(size=(432, 16)), rng.normal(size=(432, 2))
    seed = 903
    changed = y.copy()
    changed[np.random.default_rng(seed).permutation(len(x))[:200]] += 100.
    for name in NAMES:
        rows, trace = run(x, y, name, seed, 32)
        verify(trace, rows)
        other, log = run(x, changed, name, seed, 32)
        verify(log, other)
        if trace != log or any(float(b['test_rmse']) < float(a['test_rmse'])+90.
                               for a, b in zip(rows, other, strict=True)):
            raise AssertionError('Test-label isolation failed')
        for change in (dict(warm=5), dict(fusion=0.), dict(history='nan'), dict(test_rmse=1.)):
            with np.testing.assert_raises(ValueError):
                verify([dict(r, **change) for r in trace], [dict(r, **change) for r in rows])
        with np.testing.assert_raises(ValueError):
            verify(trace, [dict(r, selected_start=-1) for r in rows])
    print('Matched path, validation replay, test isolation and malformed-log checks passed.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--audit', type=Path)
    action.add_argument('--check', action='store_true')
    args = parser.parse_args()
    if args.check:
        check_toy()
    else:
        audit(args.audit)
