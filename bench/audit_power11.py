"""Offline verification, optional refit, and small tests for power11.py."""
from argparse import ArgumentParser
from itertools import product
from pathlib import Path

import numpy as np

from audit_half import group
from audit_tuning import check, read
from fast_models import dot, parameters
from power11 import (KEYS, LARGE, NAMES, POLICIES, POWERS, SEEDS, SIZES, STRENGTHS,
                     data, modes, profiles, projected, run, seeds, settings, split)
from tune import save

LOG = {'dataset', 'ntrain', 'seed', 'mode', 'trial', 'p', 'init', 'ridge', 'local', 'energy',
       'norm', 'fusion', 'strength', 'step', 'history', 'short_ratio', 'long_ratio',
       *('val_'+k for k in KEYS), *('raw_'+k for k in KEYS)}
TEST = {'policy', 'best', *KEYS, *('start_'+k for k in KEYS), *('own_'+k for k in KEYS)}


def valid(row, fields):
    return all(0 <= float(row[k]) < np.inf for k in fields)


def verify(name, n, log, rows):
    """Check a complete set of candidates and held-out decisions for a split."""
    opts = list(settings(name, n))
    candidates, selected, common, raw, scores = {}, {}, {}, {}, {}
    for r in log:
        i, p, mode = int(r['trial']), float(r['p']), r['mode']
        key = mode, i, p
        check(r.keys() == LOG and key not in candidates and mode in modes(name)
              and 0 <= i < 4 and p in POWERS, 'Invalid trial, leakage or duplicates')
        candidates[key] = r
        j = i//2
        kind, base, _, _ = opts[j]
        diff = name == 'RF1' and j == int(n >= 256) and mode == 'v11'
        ridge = n*(.025 if n < 256 else .125) if diff else base.ridge
        check(r['init'] == ('diff' if diff else kind) and float(r['local']) == base.local
              and float(r['ridge']) == ridge, 'Unexpected initializer')
        strength = STRENGTHS[i % 2]
        energy, norm = float(r['energy']), float(r['norm'])
        check(0 < energy < np.inf and 0 < norm < np.inf and float(r['strength']) == strength
              and float(r['fusion']) == strength*energy/norm, 'Incorrect graph scaling')
        h = np.array(r['history'].split(), float)
        step = float(r['step'])
        limit = 4 if mode == 'path' else 3+int(step > 0)
        check(step in (0., .25, .5, 1.) and 1 <= len(h) <= limit+1 and
              (not step or (mode != 'path' and len(h) >= 2 and h[1] < h[0])) and
              np.isfinite(h).all() and np.all(h >= 0) and np.all(np.diff(h) <= 0),
              'Invalid target history')
        check(valid(r, ['short_ratio', 'long_ratio', *('raw_'+k for k in KEYS),
                        *('val_'+k for k in KEYS)]), 'Invalid diagnostics or validation')
        start = (r['init'], j)
        value = tuple(r['raw_'+k] for k in KEYS)
        check(common.setdefault('energy', energy) == energy and
              common.setdefault((start, p), norm) == norm and
              common.setdefault(start, value) == value and
              np.isclose(common.setdefault((start, i, 'loss'), h[0]), h[0], rtol=1e-12),
              'Mismatched starts across powers or penalties')
        if name == 'RF1' and not diff:
            saved = {k: v for k, v in r.items() if k != 'mode'}
            check(common.setdefault(('shared', i, p), saved) == saved, 'Shared fit differs')
    check(set(candidates) == set(product(modes(name), range(4), POWERS)), 'Missing trials')
    for r in rows:
        mode, policy, p = r['mode'], r['policy'], float(r['p'])
        key = mode, policy, p
        check(r.keys() == LOG | TEST and key not in selected and mode in modes(name)
              and policy in POLICIES and p in POWERS, 'Duplicate or invalid test')
        selected[key] = r
        powers = (p,) if policy == 'independent' else POWERS
        best = min(range(4), key=lambda i: sum(float(candidates[mode, i, a]['val_rmse'])
                                                for a in powers))
        top = min(range(2), key=lambda j: float(candidates[mode, 2*j, 1.]['raw_rmse']))
        check(all(r[k] == v for k, v in candidates[mode, best, p].items())
              and int(r['best']) == top and valid(r, TEST-{'policy'}), 'Selection mismatch')
        values = tuple(r[k] for k in KEYS)
        check(scores.setdefault((mode, best, p), values) == values, 'Inconsistent test scores')
        for idx, prefix in ((top, 'start_'), (best//2, 'own_')):
            init = candidates[mode, 2*idx, 1.]['init']
            value = tuple(r[prefix+k] for k in KEYS)
            check(raw.setdefault((init, idx), value) == value, 'Inconsistent start scores')
    check(set(selected) == set(product(modes(name), POLICIES, POWERS)), 'Missing decisions')
    return selected


def summarize(name, n, blocks):
    for policy, mode, metric in product(POLICIES, modes(name), KEYS):
        def values(p, arm=mode, key=metric):
            return np.array([float(b[arm, policy, p][key]) for b in blocks])

        effect = values(.5)-values(1.)
        edges = dict(short_expected='', long_expected='')
        if policy == 'joint':
            for label, sign in [('short', -1), ('long', 1)]:
                shift = values(.5, key=label+'_ratio')-values(1., key=label+'_ratio')
                edges[label+'_expected'] = int((sign*shift > 0).sum())
        for p in POWERS:
            result = values(p)
            row = dict(dataset=name, ntrain=n, policy=policy, metric=metric, mode=mode, p=p,
                       n=len(result), mean=result.mean(), sd=result.std(ddof=1))
            for ref in ('start', 'own', 'v10', 'path'):
                if ref in ('start', 'own'):
                    control = values(p, key=ref+'_'+metric)
                elif ref in modes(name):
                    control = values(p, ref)
                else:
                    row[ref] = row['wins_'+ref] = row['ties_'+ref] = ''
                    continue
                row[ref], row['wins_'+ref] = control.mean(), int((result < control).sum())
                row['ties_'+ref] = int((result == control).sum())
            yield dict(**row, p05_minus_p1=effect.mean(), wins_half=int((effect < 0).sum()),
                       ties_half=int((effect == 0).sum()), median_delta=np.median(effect),
                       sd_delta=effect.std(ddof=1), **edges)


def files(folder, name, n):
    stem = f'{name}_{n}'
    return [group(read(folder/(stem+suffix))) for suffix in ('_trials.csv', '.csv')]


def by_seed(records):
    """Each small-size contrast averages four nested fits on one common test fold."""
    for name in NAMES:
        for seed, mode, policy, metric in product(SEEDS, modes(name), POLICIES, KEYS):
            scores = {}
            for p in POWERS:
                rows = [records[name, n, seed][mode, policy, p] for n in SIZES]
                scores[p] = np.mean([float(r[metric]) for r in rows])
            yield dict(dataset=name, seed=seed, mode=mode, policy=policy, metric=metric,
                       sizes=len(SIZES), p1=scores[1.], p05=scores[.5],
                       p05_minus_p1=scores[.5]-scores[1.])


def audit(folder):
    output, small_blocks, cases, checked = [], {}, 0, 0
    # Optional larger sizes must form a complete block on both datasets.
    large = any((folder/f'{name}_{n}{suffix}').exists()
                for name, n, suffix in product(NAMES, LARGE, ('.csv', '_trials.csv')))
    for name, n in product(NAMES, SIZES+(LARGE if large else ())):
        logs, tests = files(folder, name, n)
        keys = [(name, n, s) for s in seeds(n)]
        check(set(logs) == set(tests) == set(keys), 'Wrong split coverage')
        blocks = [verify(name, n, logs[k], tests[k]) for k in keys]
        if n in SIZES:
            small_blocks.update(zip(keys, blocks, strict=True))
        cases += len(keys)
        checked += sum(len(logs[k]) for k in keys)
        output.extend(summarize(name, n, blocks))
    for filename, table in [('summary.csv', output), ('seed_deltas.csv', list(by_seed(small_blocks)))]:
        path = folder/filename
        if path.exists():
            check(read(path) == [{k: str(v) for k, v in r.items()} for r in table], 'Bad summary')
        else:
            save(path, table)
    print(f'Checked {cases} paired splits, {checked} trials and {len(output)} summary rows.')


def replay(folder, cache):
    for name in NAMES:
        x, y = data(name, cache)
        for n in SIZES+LARGE:
            if not (folder/f'{name}_{n}.csv').exists() and n in LARGE:
                continue
            seed = SEEDS[0]
            rows, trace = run(x, y, name, n, seed)
            verify(name, n, trace, rows)
            for actual, saved in zip((trace, rows), files(folder, name, n), strict=True):
                for a, b in zip(actual, saved[name, n, seed], strict=True):
                    for k, value in a.items():
                        if k == 'history':
                            value = np.array(value.split(), float)
                            ref = np.array(b[k].split(), float)
                        elif isinstance(value, (float, np.floating)):
                            ref = float(b[k])
                        else:
                            check(str(value) == b[k], 'Replay changed a key or selection')
                            continue
                        np.testing.assert_allclose(value, ref, rtol=1e-9, atol=1e-11)
            print(name, n, seed, 'paired replay matched', flush=True)


def small():
    rng = np.random.default_rng(451)
    x, y = rng.normal(size=(432, 16)), rng.normal(size=(432, 2))
    seed, n = 105, 32
    other = y.copy()
    other[np.random.default_rng(seed).permutation(len(y))[:200]] += 100.
    for name in NAMES:
        rows, trace = run(x, y, name, n, seed)
        verify(name, n, trace, rows)
        tests, redo = run(x, other, name, n, seed)
        check(trace == redo and all(t['rmse'] > r['rmse']+90.
              for r, t in zip(rows, tests, strict=True)), 'Test responses affected selection')
        for edit in (dict(step=.3), dict(fusion=0.), dict(history='nan'), dict(rmse=0.),
                     dict(val_rmse=float('inf')), dict(long_ratio=-1)):
            with np.testing.assert_raises(ValueError):
                verify(name, n, [dict(t, **edit) for t in trace], rows)
        with np.testing.assert_raises(ValueError):
            verify(name, n, trace, [dict(r, best=-1) for r in rows])
        g = split(x, y, name, seed, n)[0]
        for _, p, (a, b), _ in profiles(g, name, 0):
            for graph in (g, g.with_power(.5)):
                d = projected(graph, a, b, g.dist(b), p.smooth)
                moved = b.copy()
                moved[g.T:] += d
                np.testing.assert_allclose(dot(g.x, parameters(g, a, moved)),
                                           dot(g.x, parameters(g, a, b)), atol=1e-11)
    print('Both powers pass center invariance, test isolation and damaged-log checks.')


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--audit', type=Path)
    action.add_argument('--replay', type=Path)
    action.add_argument('--check', action='store_true')
    parser.add_argument('--cache', default='.cache')
    args = parser.parse_args()
    if args.check:
        small()
    elif args.replay:
        replay(args.replay, args.cache)
    else:
        audit(args.audit)
