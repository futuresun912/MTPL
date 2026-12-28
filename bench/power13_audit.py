"""Audit validation stability and compare the 200-row policy with v11."""
from argparse import ArgumentParser
from itertools import product
from pathlib import Path

import numpy as np

import power11
from audit_half import group
from audit_tuning import check, read
from power13 import (BUDGETS, KEYS, NAMES, POLICIES, POWERS, SEEDS, SIZES, STRENGTHS,
                     data, decisions, run, save)

META = {'dataset', 'ntrain', 'seed'}
LOG = META | {'trial', 'p', 'init', 'ridge', 'local', 'energy', 'norm', 'fusion', 'strength',
              'step', 'history', 'short_ratio', 'long_ratio',
              *(f'{k}_{n}' for k in ('val', 'raw') for n in BUDGETS)}
TEST = META | {'trial', 'p', 'policy', 'nval', 'best', 'auto', *KEYS, *('start_'+k for k in KEYS)}


def valid(row, columns):
    return all(0 <= float(row[k]) < np.inf for k in columns)


def verify(name, n, trace, rows):
    """Recompute selections from the stored validation grid before reading scores."""
    configs = list(power11.settings(name, n))
    grid, shared, selected = {}, {}, {}
    for r in trace:
        i, p = int(r['trial']), float(r['p'])
        check(r.keys() == LOG and 0 <= i < 4 and p in POWERS and (i, p) not in grid,
              'Unexpected or duplicated trial')
        grid[i, p] = r
        j = i//2
        kind, cfg, _, _ = configs[j]
        diff = name == 'RF1' and j == int(n >= 256)
        ridge = n*(.025 if n < 256 else .125) if diff else cfg.ridge
        check(r['init'] == ('diff' if diff else kind) and float(r['ridge']) == ridge
              and float(r['local']) == cfg.local, 'Bad warm start')
        strength = STRENGTHS[i % 2]
        energy, norm = float(r['energy']), float(r['norm'])
        check(0 < energy < np.inf and 0 < norm < np.inf and float(r['strength']) == strength
              and float(r['fusion']) == strength*energy/norm, 'Graph weight mismatch')
        step = float(r['step'])
        h = np.array(r['history'].split(), float)
        check(step in (0., .25, .5, 1.) and 1 <= len(h) <= 4+int(step > 0)
              and (not step or (len(h) > 1 and h[1] < h[0])) and np.isfinite(h).all()
              and np.all(h >= 0) and np.all(np.diff(h) <= 0), 'Invalid objective trajectory')
        check(valid(r, {'short_ratio', 'long_ratio', *(f'val_{b}' for b in BUDGETS),
                        *(f'raw_{b}' for b in BUDGETS)}), 'Invalid edge or validation score')
        raw = tuple(r[f'raw_{b}'] for b in BUDGETS)
        check(shared.setdefault('energy', energy) == energy and shared.setdefault((j, p), norm) == norm
              and shared.setdefault(('raw', j), raw) == raw and
              np.isclose(shared.setdefault(('initial', i), h[0]), h[0], rtol=1e-12, atol=1e-12),
              'Different starts across powers or strengths')
    check(set(grid) == set(product(range(4), POWERS)), 'Incomplete grid')
    for r in rows:
        b, policy, p = int(r['nval']), r['policy'], float(r['p'])
        key = b, policy, p
        check(r.keys() == TEST and b in BUDGETS and policy in POLICIES and p in POWERS
              and key not in selected, 'Unexpected or duplicated test score')
        powers = (p,) if policy == 'independent' else POWERS
        i = min(range(4), key=lambda j: sum(float(grid[j, a][f'val_{b}']) for a in powers))
        top = min(range(2), key=lambda j: float(grid[2*j, 1.][f'raw_{b}']))
        best = min(POWERS, key=lambda a: min(float(grid[j, a][f'val_{b}']) for j in range(4)))
        check(int(r['trial']) == i and int(r['best']) == top and
              int(r['auto']) == int(policy == 'independent' and p == best), 'Selection mismatch')
        check(valid(r, KEYS) and valid(r, ['start_'+k for k in KEYS]), 'Invalid test error')
        for slot, prefix in [(('test', i, p), ''), (('start', top), 'start_')]:
            value = tuple(r[prefix+k] for k in KEYS)
            check(shared.setdefault(slot, value) == value, 'Repeated prediction differs')
        selected[key] = {**r, **grid[i, p]}
    check(set(selected) == set(product(BUDGETS, POLICIES, POWERS)), 'Incomplete selection')
    return selected


def summarize(name, n, blocks):
    for budget, policy, metric in product(BUDGETS, POLICIES, KEYS):
        def values(p, field=metric, b=budget):
            return np.array([float(g[b, policy, p][field]) for g in blocks])

        one, half = values(1.), values(.5)
        start = values(1., 'start_'+metric)
        diff = half-one
        common = dict(dataset=name, ntrain=n, nval=budget, policy=policy, metric=metric,
                      n=len(blocks), start=start.mean(), p1=one.mean(), sd_p1=one.std(ddof=1),
                      p05=half.mean(), sd_p05=half.std(ddof=1), p05_minus_p1=diff.mean(),
                      sd_delta=diff.std(ddof=1), wins_half=int((diff < 0).sum()),
                      ties_half=int((diff == 0).sum()), wins_p1_start=int((one < start).sum()),
                      wins_p05_start=int((half < start).sum()))
        for p, s in zip(POWERS, ('p1', 'p05')):
            common['changed_'+s] = int((values(p, 'trial') != values(p, 'trial', 200)).sum())
        common.update(auto='', auto_half='', changed_auto='', short_expected='', long_expected='')
        if policy == 'independent':
            use = values(.5, 'auto')
            common.update(auto=np.where(use, half, one).mean(), auto_half=int(use.sum()),
                          changed_auto=int((use != values(.5, 'auto', 200)).sum()))
        else:
            for label, sign in (('short', -1), ('long', 1)):
                shift = values(.5, label+'_ratio')-values(1., label+'_ratio')
                common[label+'_expected'] = int((sign*shift > 0).sum())
        yield common


def by_seed(name, blocks):
    """Keep the four nested sizes together for within-seed comparisons."""
    for s, b, k in product(SEEDS, BUDGETS, KEYS):
        rows = [blocks[name, n, s] for n in SIZES]
        one, half = [[float(r[b, 'independent', p][k]) for r in rows] for p in POWERS]
        auto = [y if int(r[b, 'independent', .5]['auto']) else x
                for x, y, r in zip(one, half, rows, strict=True)]
        yield dict(dataset=name, seed=s, nval=b, metric=k, p1=np.mean(one), p05=np.mean(half),
                   auto=np.mean(auto), p05_minus_p1=np.mean(half)-np.mean(one))


def files(folder, name):
    return [group(read(folder/(name+suffix))) for suffix in ('_trials.csv', '.csv')]


def audit(folder):
    summary, pairs = [], []
    for name in NAMES:
        logs, tests = files(folder, name)
        keys = list(product([name], SIZES, SEEDS))
        check(set(logs) == set(tests) == set(keys), 'Wrong split coverage')
        blocks = {k: verify(name, k[1], logs[k], tests[k]) for k in keys}
        for n in SIZES:
            summary.extend(summarize(name, n, [blocks[name, n, s] for s in SEEDS]))
        pairs.extend(by_seed(name, blocks))
    for filename, table in [('summary.csv', summary), ('seed_deltas.csv', pairs)]:
        path = folder/filename
        if path.exists():
            check(read(path) == [{k: str(v) for k, v in r.items()} for r in table], 'Bad summary')
        else:
            save(path, table)
    print(f'Checked {len(summary)} exponent comparisons and {len(pairs)} per-seed averages.')


def compare_previous(x, y, name, n, seed, rows, trace):
    """Use the unmodified v11 runner as an independent implementation check."""
    tests, log = power11.run(x, y, name, n, seed)
    old = {(r['trial'], r['p']): r for r in log if r['mode'] == 'v11'}
    for r in trace:
        a = old[int(r['trial']), float(r['p'])]
        for k in ('energy', 'norm', 'fusion', 'step', 'short_ratio', 'long_ratio', 'ridge', 'local'):
            np.testing.assert_allclose(float(r[k]), a[k], rtol=1e-9, atol=1e-11)
        np.testing.assert_allclose(np.array(r['history'].split(), float),
                                   np.array(a['history'].split(), float), rtol=1e-9, atol=1e-11)
        for prefix in ('val_', 'raw_'):
            np.testing.assert_allclose(float(r[prefix+'200']), a[prefix+'rmse'], rtol=1e-9, atol=1e-11)
    selected = {(r['policy'], r['p']): r for r in tests if r['mode'] == 'v11'}
    for r in rows:
        if int(r['nval']) == 200:
            a = selected[r['policy'], float(r['p'])]
            check(int(r['trial']) == a['trial'] and int(r['best']) == a['best'], 'v11 selection changed')
            for k in KEYS:
                for prefix in ('', 'start_'):
                    np.testing.assert_allclose(float(r[prefix+k]), a[prefix+k], rtol=1e-9, atol=1e-11)


def replay(folder, cache):
    for name in NAMES:
        x, y = data(name, cache)
        logs, tests = files(folder, name)
        for n in SIZES:
            key = name, n, SEEDS[0]
            rows, trace = run(x, y, *key)
            for actual, saved in ((trace, logs[key]), (rows, tests[key])):
                for r, s in zip(actual, saved, strict=True):
                    for k, v in r.items():
                        if k == 'history':
                            np.testing.assert_allclose(np.array(v.split(), float),
                                                       np.array(s[k].split(), float),
                                                       rtol=1e-9, atol=1e-11)
                        elif isinstance(v, (float, np.floating)):
                            np.testing.assert_allclose(v, float(s[k]), rtol=1e-9, atol=1e-11)
                        else:
                            check(str(v) == s[k], 'Changed selection or split')
            compare_previous(x, y, *key, rows, trace)
            print(name, n, 'all validation budgets replayed and v11 matched', flush=True)


def small():
    rng = np.random.default_rng(349)
    x, y = rng.normal(size=(432, 16)), rng.normal(size=(432, 2))
    seed, n = 451, 32
    order = np.random.default_rng(seed).permutation(len(y))
    for name in NAMES:
        rows, trace = run(x, y, name, n, seed)
        verify(name, n, trace, rows)
        compare_previous(x, y, name, n, seed, rows, trace)
        alt = y.copy()
        alt[order[:200]] += 100.
        tests, redo = run(x, alt, name, n, seed)
        check(trace == redo and all(t['rmse'] > r['rmse']+90.
              for r, t in zip(rows, tests, strict=True)), 'Test responses affected fitting')
        for b in BUDGETS[:-1]:
            alt = y.copy()
            alt[order[200+b:400]] += 100.
            tests, redo = run(x, alt, name, n, seed)
            check([r for r in tests if r['nval'] <= b] == [r for r in rows if r['nval'] <= b],
                  'Unused validation rows affected selection')
            for old, new in zip(trace, redo, strict=True):
                check(old[f'val_{b}'] == new[f'val_{b}'] and new['val_200'] > old['val_200']+50.,
                      'Validation prefix isolation failed')
        for edit in (dict(fusion=0.), dict(rmse=0.), dict(val_50=np.inf), dict(history='1 2')):
            with np.testing.assert_raises(ValueError):
                verify(name, n, [dict(trace[0], **edit), *trace[1:]], rows)
        for edit in (dict(auto=1-rows[0]['auto']), dict(trial=-1), dict(nmse=np.nan)):
            with np.testing.assert_raises(ValueError):
                verify(name, n, trace, [dict(rows[0], **edit), *rows[1:]])
    equal = {(i, p): {f'{k}_{b}': 1. for k in ('raw', 'val') for b in BUDGETS}
             for i, p in product(range(4), POWERS)}
    for r in decisions(equal):
        check(r['trial'] == r['best'] == 0 and
              r['auto'] == int(r['policy'] == 'independent' and r['p'] == 1.), 'Tie policy')
    print('v11 parity, test isolation, validation prefixes, ties and damaged-log rejection passed.')


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--check', action='store_true')
    action.add_argument('--audit', type=Path)
    action.add_argument('--replay', type=Path)
    parser.add_argument('--cache', default='.cache')
    args = parser.parse_args()
    if args.check:
        small()
    elif args.replay:
        replay(args.replay, args.cache)
    else:
        audit(args.audit)
