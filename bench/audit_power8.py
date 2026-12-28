"""Replay the validation choices for the small-sample secant study."""
import argparse
from pathlib import Path

import numpy as np

from audit_half import POLICIES, POWERS, check, group, read
from fast_models import parameters
from half_pair import split
from power5 import SIZES, profiles
from power5_audit import check_control, save
from power8 import MODES, NAMES, SEEDS, correct, run


def verify(trials, rows, previous=False):
    """Check one seed and size, including reused controls and fixed decisions."""
    modes = ('previous',) if previous else MODES
    if len(trials) != 8*len(modes) or len(rows) != 4*len(modes):
        raise ValueError('Unexpected trial or selection counts')
    for r in trials:
        name, n, idx = r['dataset'], int(r['ntrain']), int(r['profile'])
        if name == 'SARCOS':
            kind = 'tangent' if previous else 'corrected'
            width, reg = (4., .01) if idx == 0 else (8., .005)
            expected = kind, width, reg, .25, 1.
        elif name == 'RF1':
            if idx == 0:
                expected = 'stable', 0., 0., (n/100)**2, n/(n+30)
            elif previous:
                expected = 'stable', 0., 0., 4*(n/100)**2, 1.
            else:
                expected = 'persistence', 0., 0., .04*n, .5
        else:
            raise ValueError('Unexpected dataset')
        actual = (r['init'], *(float(r[k]) for k in ('width', 'reg', 'ridge', 'local')))
        if actual != expected:
            raise ValueError('Unexpected initializer')
        if (any(k in r for k in ('test_rmse', 'selected_start_rmse', 'start_rmse', 'fixed_rmse'))
                or (int(r['nval']), int(r['ntest'])) != (200, 200)
                or (int(r['inner']), int(r['outer'])) != (2, 4)
                or not 0 <= int(r['steps']) <= 4 or float(r['val_rmse']) < 0
                or (float(r['factor']), float(r['l1']), float(r['smooth'])) != (.25, 1/64, .05)):
            raise ValueError('Invalid holdout, penalty, budget or score')
    choices, controls, scores, plain = {}, {}, {}, {}
    for mode in modes:
        log = [r for r in trials if r.get('mode', 'previous') == mode]
        results = [r for r in rows if r.get('mode', 'previous') == mode]
        pairs = check(log, results)
        check_control(log, results)
        choices[mode] = pairs
        if previous:
            continue
        for r in log:
            h = np.array(r['history'].split(), dtype=float)
            if (len(h) != int(r['steps'])+1 or not np.isfinite(h).all()
                    or h[0] != float(r['initial']) or h[-1] != float(r['final'])
                    or np.any(np.diff(h) > 0)):
                raise ValueError('Invalid objective history')
            key = int(r['trial']), float(r['p'])
            scale = float(r['scale'])
            if not 0 < scale < np.inf:
                raise ValueError('Invalid factor scale')
            if mode == MODES[0]:
                if scale != 1:
                    raise ValueError('Unexpected scale')
                plain[key] = r
            else:
                ref = plain[key]
                skip = ('mode', 'scale', 'initial', 'history', 'steps', 'final',
                        'start_median_edge', 'start_mean_edge', 'val_rmse')
                if any(r[k] != ref[k] for k in ref if k not in skip):
                    raise ValueError('Different candidate settings across representations')
                if float(r['initial']) > float(ref['initial'])*(1+1e-10):
                    raise ValueError('Scalar balancing increased the initial objective')
                for k in ('start_median_edge', 'start_mean_edge'):
                    np.testing.assert_allclose(scale*float(r[k]), float(ref[k]), rtol=1e-10)
        for idx in range(4):
            scales = {float(r['scale']) for r in log if int(r['trial']) == idx}
            if len(scales) != 1:
                raise ValueError('Powers used different initial scales')
        for (policy, power), row in pairs.items():
            if row['fixed_trial'] != choices[MODES[0]][policy,power]['trial']:
                raise ValueError('Incorrect fixed candidate')
            for k, s in (('trial', 'test_rmse'), ('fixed_trial', 'fixed_rmse')):
                key = mode, power, int(row[k])
                v = float(row[s])
                if not 0 <= v < np.inf or scores.setdefault(key, v) != v:
                    raise ValueError('Invalid held-out control')
            for k, s in (('profile', 'start_rmse'), ('selected_start', 'selected_start_rmse')):
                if controls.setdefault(int(row[k]), row[s]) != row[s]:
                    raise ValueError('Different scores for the same raw start')
    return choices


def summarize(name, n, policy, blocks):
    def values(mode, p, key='test_rmse'):
        return np.array([float(b[mode][policy,p][key]) for b in blocks])

    def stats(label, diff):
        return {label: diff.mean(), label+'_sd': diff.std(ddof=1),
                label+'_wins': int((diff < 0).sum()), label+'_ties': int((diff == 0).sum())}

    for mode in ('previous', *MODES):
        one, half = [values(mode, p) for p in POWERS]
        start = values(mode, 1., 'selected_start_rmse')
        row = dict(dataset=name, ntrain=n, policy=policy, mode=mode, repeats=len(blocks),
                   rmse_p1=one.mean(), rmse_p05=half.mean(), selected_start=start.mean())
        row.update(stats('p05_minus_p1', half-one))
        for p, label in zip(POWERS, ('p1', 'p05'), strict=True):
            v = values(mode, p)
            row[label+'_sd'] = v.std(ddof=1)
            row[label+'_mean_steps'] = values(mode, p, 'steps').mean()
            row.update(stats(label+'_minus_start', v-start))
            row.update(stats(label+'_minus_previous', v-values('previous', p)))
            fixed = values('balanced', p, 'fixed_rmse')-values('secant', p)
            for k, value in stats(label+'_fixed_minus_secant', fixed).items():
                row[k] = value if mode == 'balanced' else ''
        yield row


def audit(folder):
    summary = []
    for name in NAMES:
        ref = folder/'previous'/f'{name}_{SEEDS.start}'
        base = folder/name
        logs, rows, old, selected = (group(read(path)) for path in
            (folder/f'{name}_trials.csv', base.with_suffix('.csv'),
             ref.with_name(ref.name+'_trials.csv'), ref.with_suffix('.csv')))
        keys = {(name, n, s) for n in SIZES for s in SEEDS}
        if any(set(d) != keys for d in (logs, rows, old, selected)):
            raise ValueError('Missing or unexpected splits')
        for n in SIZES:
            blocks = []
            for seed in SEEDS:
                key = name, n, seed
                blocks.append({**verify(old[key], selected[key], previous=True),
                               **verify(logs[key], rows[key])})
            for policy in POLICIES:
                summary.extend(summarize(name, n, policy, blocks))
    path = folder/'summary.csv'
    if path.exists():
        records = read(path)
        for a, b in zip(records, summary, strict=True):
            if set(a) != set(b):
                raise ValueError('Unexpected summary fields')
            for key, value in b.items():
                if isinstance(value, (float, np.floating)):
                    np.testing.assert_allclose(float(a[key]), value, atol=1e-14, rtol=1e-12)
                elif a[key] != str(value):
                    raise ValueError(f'Wrong summary value for {key}')
    else:
        save(path, summary)
    print('Verified 80 paired splits, 1,920 trials and 48 summary rows.')


def self_test():
    rng = np.random.default_rng(8782)
    seed = 283
    x, y = rng.normal(size=(435, 9)), rng.normal(size=(435, 3))
    test = np.random.default_rng(seed).permutation(len(x))[:200]
    changed = y.copy()
    changed[test] += 100.
    g = split(x, y, 'SARCOS', seed, 35)[0]
    pair = next(profiles(g, 'SARCOS'))[2]
    before = parameters(g, *pair)
    after = parameters(g, *correct(g, pair))
    np.testing.assert_allclose((before*g.x).sum(1), (after*g.x).sum(1), rtol=1e-10, atol=1e-10)
    if np.allclose(before, after):
        raise AssertionError('No slope correction')
    for name in NAMES:
        rows, log = run(x, y, name, seed, 35)
        verify(log, rows)
        perturbed, trace = run(x, changed, name, seed, 35)
        if trace != log:
            raise AssertionError('Test labels affected tuning')
        for a, b in zip(rows, perturbed, strict=True):
            for k in ('trial', 'selected_start', 'fixed_trial'):
                if a[k] != b[k]:
                    raise AssertionError('Test labels affected selection')
            if b['test_rmse'] < a['test_rmse']+90:
                raise AssertionError('Expected changed test errors')
        with np.testing.assert_raises(ValueError):
            verify(log, [dict(r, fixed_trial=-1) for r in rows])
        with np.testing.assert_raises(ValueError):
            verify(log[:-1], rows)
    print('Secant invariance, paired scaling, test-label isolation and audit checks passed.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--audit', type=Path)
    action.add_argument('--check', action='store_true')
    args = parser.parse_args()
    if args.check:
        self_test()
    else:
        audit(args.audit)
