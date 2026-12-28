"""Verify the local-step experiment, with optional raw-data replay."""
import argparse
from pathlib import Path

import numpy as np

from audit_half import POLICIES, POWERS, check, group, read
from audit_power9 import verify as verify_v9
from datasets import load
from fast_models import dot, objective, parameters
from half_pair import split
from power5_audit import save
from power10 import (MODES, NAMES, RATES, RUNNERS, SEEDS, SIZES, STEPS,
                     candidates, direction, refine, river_start, run, settings)

SHARED = ('dataset', 'seed', 'ntrain', 'nval', 'ntest', 'profile', 'init', 'width',
          'reg', 'ridge', 'local', 'strength', 'energy', 'norm', 'fusion', 'factor',
          'l1', 'inner', 'smooth', 'start_median_edge', 'start_mean_edge', 'initial',
          'val_start')
HELD_OUT = {'test_rmse', 'policy', 'selected_start_rmse', 'start_rmse', 'selected_start'}


def verify(old, reference, trials, rows):
    """Validate one paired split, matching all pre-step quantities to v9."""
    blocks = verify_v9(old, reference)
    baseline = {(int(r['trial']), float(r['p'])): r for r in old if r['mode'] == 'direct'}
    if len(trials) != 16 or len(rows) != 8:
        raise ValueError('Missing v10 candidates or selections')
    scores, raw, short = {}, {}, {}
    for mode in MODES:
        log = [t for t in trials if t['mode'] == mode]
        selected = [r for r in rows if r['mode'] == mode]
        blocks[mode] = check(log, selected)
        for t in log:
            ref = baseline[int(t['trial']), float(t['p'])]
            if HELD_OUT & t.keys() or any(t[k] != ref[k] for k in SHARED):
                raise ValueError('Test fields or altered start, data or penalty')
            if (int(t['outer']) != 3 or float(t['rate']) != RATES[t['dataset']]
                    or float(t['val_rmse']) < 0 or any(not 0 <= float(t[k]) < np.inf
                                                       for k in ('short_ratio','long_ratio'))):
                raise ValueError('Invalid budget, validation score or edge statistic')
            h = np.array(t['history'].split(), dtype=float)
            alpha = float(t['alpha'])
            steps, target = int(t['steps']), int(t['target_steps'])
            if (alpha not in (0., *STEPS) or (mode == 'short' and alpha)
                    or not 0 <= target <= 3 or steps != target+int(alpha > 0)
                    or len(h) != steps+1 or not np.isfinite(h).all()
                    or np.any(np.diff(h) > 0) or (alpha and h[1] >= h[0])
                    or h[0] != float(t['initial']) or h[-1] != float(t['final'])):
                raise ValueError('Invalid step or objective trace')
            key = int(t['trial']), float(t['p'])
            if mode == 'short':
                short[key] = t
            elif not alpha and any(t[k] != v for k, v in short[key].items() if k != 'mode'):
                raise ValueError('Rejected update changed fit')
    for r in [*reference, *rows]:
        if r['selected_start'] != reference[0]['selected_start']:
            raise ValueError('Raw validation winner changed')
        for key, field in [('profile','start_rmse'), ('selected_start','selected_start_rmse')]:
            idx, value = int(r[key]), float(r[field])
            if not 0 <= value < np.inf or raw.setdefault(idx, value) != value:
                raise ValueError('Invalid raw test control')
        key = r['mode'], int(r['trial']), float(r['p'])
        if scores.setdefault(key, r['test_rmse']) != r['test_rmse']:
            raise ValueError('Inconsistent reused score')
    return blocks


def summarize(name, n, policy, blocks):
    def values(mode, p, field='test_rmse'):
        return np.array([float(b[mode][policy,p][field]) for b in blocks])

    def stats(label, diff):
        return {label: diff.mean(), label+'_sd': diff.std(ddof=1),
                label+'_wins': (diff < 0).sum(), label+'_ties': (diff == 0).sum()}

    for mode in ('direct', 'path', *MODES):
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
            for ref in ('direct', 'path', 'short'):
                row.update(stats(label+'_minus_'+ref, v-values(ref, p)))
            row[label+'_accepted'] = (int((values(mode, p, 'alpha') > 0).sum())
                                       if mode == 'anchor' else '')
        for field, sign in [('short_ratio', -1), ('long_ratio', 1)]:
            row[field+'_expected'] = ''
            if policy == 'joint':
                diff = values(mode, .5, field)-values(mode, 1., field)
                row[field+'_expected'] = int((sign*diff > 0).sum())
        yield row


def files(folder, name, version):
    return tuple(group(read(folder/f'{name}_{version}{suffix}.csv'))
                 for suffix in ('_trials', ''))


def audit(folder):
    summary = []
    for name in NAMES:
        records = [table for version in RUNNERS for table in files(folder, name, version)]
        keys = {(name, n, s) for n in SIZES for s in SEEDS}
        if any(set(table) != keys for table in records):
            raise ValueError('Incorrect dataset, size or seed coverage')
        for n in SIZES:
            blocks = [verify(*(table[name,n,s] for table in records)) for s in SEEDS]
            for policy in POLICIES:
                summary.extend(summarize(name, n, policy, blocks))
    path = folder/'summary.csv'
    if path.exists():
        for row, expected in zip(read(path), summary, strict=True):
            if row != {k: str(v) for k, v in expected.items()}:
                raise ValueError('Saved summary differs from logs')
    else:
        save(path, summary)
    print('Verified 160 paired splits, 5,120 trials, 2,560 selections and 64 summary rows.')


def replay(folder, cache):
    """Refit the first evaluation seed at every size under both versions."""
    seed = SEEDS[0]
    for name in NAMES:
        xs, ys = load('SARCOS_full' if name == 'SARCOS' else name, cache)
        x, y = xs[0], np.column_stack(ys)
        for version, runner in RUNNERS.items():
            log, results = files(folder, name, version)
            for n in SIZES:
                key = name, n, seed
                rows, trace = runner(x, y, name, seed, n)
                for actual, saved in zip(trace+rows, log[key]+results[key], strict=True):
                    if actual.keys() != saved.keys():
                        raise ValueError('Different fields on replay')
                    for k, v in actual.items():
                        if str(v) == saved[k]:
                            continue
                        if k == 'history':
                            v = np.array(v.split(), float)
                            ref = np.array(saved[k].split(), float)
                        elif isinstance(v, (float, np.floating)):
                            ref = float(saved[k])
                        else:
                            raise ValueError(f'Unexpected {k} for {key} in {version}')
                        np.testing.assert_allclose(v, ref, rtol=1e-9, atol=1e-11)
    print(f'Replayed {seed} at all four sizes on both datasets and versions.')


def check_toy():
    rng = np.random.default_rng(103)
    x, y = rng.normal(size=(432, 16)), rng.normal(size=(432, 2))
    seed = 106
    changed = y.copy()
    changed[np.random.default_rng(seed).permutation(len(x))[:200]] += 100.
    for name in NAMES:
        base, old = RUNNERS['v9'](x, y, name, seed, 32)
        rows, trace = run(x, y, name, seed, 32)
        verify(old, base, trace, rows)
        other, log = run(x, changed, name, seed, 32)
        if trace != log or any(b['test_rmse'] < a['test_rmse']+90.
                               for a, b in zip(rows, other, strict=True)):
            raise AssertionError('Test-label isolation failed')
        for change in (dict(alpha=.3), dict(rate=1.), dict(fusion=0.), dict(test_rmse=1.),
                       dict(history='nan'), dict(target_steps=4), dict(short_ratio=np.nan)):
            with np.testing.assert_raises(ValueError):
                verify(old, base, [dict(r, **change) for r in trace],
                       [dict(r, **change) for r in rows])
        with np.testing.assert_raises(ValueError):
            verify(old, base, trace, [dict(r, selected_start=-1) for r in rows])
        g = split(x, y, name, seed, 32)[0]
        _, p, _, _ = next(settings('RF1', 32))
        a, b = river_start(g, p, False)
        d = direction(g, a, b, name)
        center = dot(g.x, parameters(g, a, b))
        for _, c, _ in candidates(g, b, d):
            np.testing.assert_allclose(dot(g.x, parameters(g, a, c)), center, atol=1e-12)
        for graph in (g, g.with_power(.5)):
            initial, _ = objective(graph, a, b, p)
            bad = list(candidates(g, b, np.full_like(d, 1e6)))
            _, h, _, alpha = refine(graph, p, (a, b), initial, bad, RATES[name])
            if alpha or h[0] != initial:
                raise AssertionError('Bad local proposal survived')
    print('Center preservation, rejection, label isolation and malformed-log checks passed.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--audit', type=Path)
    action.add_argument('--replay', type=Path)
    action.add_argument('--check', action='store_true')
    parser.add_argument('--cache', default='.cache')
    args = parser.parse_args()
    if args.check:
        check_toy()
    elif args.replay:
        replay(args.replay, args.cache)
    else:
        audit(args.audit)
