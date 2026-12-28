"""Compare two fixed optimization budgets under the power5 validation protocol."""
import argparse
import csv
from dataclasses import replace
from pathlib import Path

import numpy as np

from audit_half import POLICIES, POWERS, check, group, read
from datasets import load
from fast_models import fit, parameters, queries
from half_pair import score, split
from power5 import RATE, STRENGTHS, profiles
from power5_audit import check_control

NAMES = ('SARCOS', 'RF1')
SIZES = (100, 500)
SEEDS = range(310270, 310280)
CAPS = (4, 12)


def select(g, val, truth, means, name):
    """Select every model for both budgets without any test data."""
    q = queries(g, val)
    half = g.with_power(.5)
    trials, models, starts, costs = {}, {}, [], []
    for index, (kind, base, pair, width, reg) in enumerate(profiles(g, name)):
        starts.append(parameters(g, *pair))
        costs.append(score(starts[-1], q, means, truth))
        d = g.dist(pair[1])
        local = d[g.i >= g.T]
        total = half.fusion_norm(d)
        scale = g.fusion_norm(d)/total if total > 0 else 1/(2*len(d))
        for j, strength in enumerate(STRENGTHS):
            trial = 2*index+j
            for graph, ratio in ((g, 1.), (half, scale)):
                for cap in CAPS:
                    key = cap, trial, graph.p
                    p = replace(base, fusion=strength*ratio, outer=cap)
                    theta, h = fit(graph, p, initial_pair=pair, rate=RATE)
                    if not np.isfinite(h).all() or np.any(np.diff(h) > 0):
                        raise ArithmeticError('Invalid target objective trajectory')
                    models[key] = theta
                    trials[key] = dict(trial=trial, p=graph.p, profile=index, init=kind,
                        width=width, reg=reg, ridge=p.ridge, local=p.local, rate=RATE,
                        factor=p.factor, l1=p.l1, strength=strength, fusion=p.fusion,
                        inner=p.inner, outer=cap, smooth=p.smooth, steps=len(h)-1,
                        initial=h[0], final=h[-1], history=' '.join(map(str, h.tolist())),
                        start_median_edge=np.median(local), start_mean_edge=local.mean(),
                        val_start=costs[-1], val_rmse=score(theta, q, means, truth))
    chosen = {}
    for cap in CAPS:
        loss = np.array([[trials[cap,j,p]['val_rmse'] for p in POWERS] for j in range(4)])
        joint = loss.mean(1).argmin()
        for k, power in enumerate(POWERS):
            chosen[cap,'independent',power] = loss[:, k].argmin()
            chosen[cap,'joint',power] = joint
    return trials, models, starts, chosen, np.argmin(costs)


def run(x, y, name, seed, n):
    g, val, truth, test, targets, means = split(x, y, name, seed, n)
    trials, models, starts, chosen, best = select(g, val, truth, means, name)
    q = queries(g, test)
    meta = dict(dataset=name, seed=seed, ntrain=n, nval=200, ntest=200)
    controls = [score(start, q, means, targets) for start in starts]
    rows, errors = [], {}
    for (cap, policy, power), j in chosen.items():
        # Also continue the shorter run's validation winner without retuning.
        fixed = chosen[CAPS[0],policy,power]
        for idx in (fixed, j):
            key = cap, idx, power
            if key not in errors:
                errors[key] = score(models[key], q, means, targets)
        trial = trials[cap,j,power]
        rows.append(dict(**meta, policy=policy, **trial, test_rmse=errors[cap,j,power],
                         fixed_trial=fixed, fixed_rmse=errors[cap,fixed,power],
                         start_rmse=controls[trial['profile']], selected_start=best,
                         selected_start_rmse=controls[best]))
    return rows, [dict(**meta, **trial) for trial in trials.values()]


def study(folder, cache, name):
    folder.mkdir(exist_ok=True, parents=True)
    path, trace = folder/f'{name}.csv', folder/f'{name}_trials.csv'
    if path.exists() or trace.exists():
        raise FileExistsError('Use a fresh output folder')
    xs, ys = load('SARCOS_full' if name == 'SARCOS' else name, cache)
    if not all(np.array_equal(xs[0], x) for x in xs):
        raise ValueError('Expected common designs')
    x, y = xs[0], np.column_stack(ys)
    del xs
    with path.open('x', newline='') as dest, trace.open('x', newline='') as log:
        for n in SIZES:
            for seed in SEEDS:
                results, trials = run(x, y, name, seed, n)
                if n == SIZES[0] and seed == SEEDS.start:
                    writer = csv.DictWriter(dest, fieldnames=results[0])
                    logger = csv.DictWriter(log, fieldnames=trials[0])
                    writer.writeheader()
                    logger.writeheader()
                writer.writerows(results)
                logger.writerows(trials)
                dest.flush()
                log.flush()
                print(name, seed, n, 'complete', flush=True)


def verify(trials, rows):
    """Replay validation decisions and check that each short path is a prefix."""
    for r in trials+rows:
        if (int(r['outer']) not in CAPS or int(r['inner']) != 2
                or (int(r['nval']), int(r['ntest'])) != (200, 200)):
            raise ValueError('Bad budget or holdout counts')
    paths, choices, selected, scores = {}, {}, {}, {}
    for cap in CAPS:
        log = [r for r in trials if int(r['outer']) == cap]
        block = [r for r in rows if int(r['outer']) == cap]
        choices[cap] = check(log, block)
        check_control(log, block)
        for r in log:
            key = int(r['trial']), float(r['p'])
            h = np.array(r['history'].split(), dtype=float)
            if (len(h)-1 != int(r['steps']) or len(h) > cap+1 or not np.isfinite(h).all()
                    or h[0] != float(r['initial']) or h[-1] != float(r['final'])
                    or np.any(np.diff(h) > 0) or float(r['val_rmse']) < 0):
                raise ValueError('Invalid objective history or RMSE')
            if cap == CAPS[0]:
                paths[key] = r, h
            else:
                short, prefix = paths[key]
                if any(r[k] != short[k] for k in r
                       if k not in ('outer', 'steps', 'history', 'final', 'val_rmse')):
                    raise ValueError('Different settings across budgets')
                np.testing.assert_array_equal(prefix, h[:CAPS[0]+1])
                if len(h) == len(prefix) and r['val_rmse'] != short['val_rmse']:
                    raise ValueError('Validation changed at identical stopping point')
        for (policy, power), r in choices[cap].items():
            fixed = choices[CAPS[0]][policy, power]
            if int(r['fixed_trial']) != int(fixed['trial']):
                raise ValueError('Wrong fixed profile')
            for j, metric in (('profile', 'start_rmse'), ('selected_start', 'selected_start_rmse')):
                if selected.setdefault(int(r[j]), r[metric]) != r[metric]:
                    raise ValueError('Raw control changed across budgets')
            for j, metric in (('trial', 'test_rmse'), ('fixed_trial', 'fixed_rmse')):
                key = cap, int(r[j]), power
                error = float(r[metric])
                if not 0 <= error < np.inf or scores.setdefault(key, error) != error:
                    raise ValueError('Inconsistent held-out RMSE')
    return choices


def summarize(name, n, policy, splits):
    """Compute differences within each seed before aggregation."""
    def column(cap, power, field='test_rmse'):
        return np.array([float(s[cap][policy,power][field]) for s in splits])
    def stats(label, values):
        return {label: values.mean(), label+'_sd': values.std(ddof=1),
                label+'_wins': int((values < 0).sum()), label+'_ties': int((values == 0).sum())}
    for cap in CAPS:
        unit, half = (column(cap, p) for p in POWERS)
        control = column(cap, 1., 'selected_start_rmse')
        row = dict(dataset=name, ntrain=n, policy=policy, outer=cap, repeats=len(splits),
                   rmse_p1=unit.mean(), rmse_p05=half.mean(), selected_start=control.mean())
        row.update(stats('p05_minus_p1', half-unit))
        for power, label in zip(POWERS, ('p1', 'p05')):
            current = column(cap, power)
            short = column(CAPS[0], power)
            fixed = column(cap, power, 'fixed_rmse')
            row[label+'_mean_steps'] = column(cap, power, 'steps').mean()
            row[label+'_switches'] = int((column(cap, power, 'trial') !=
                                           column(cap, power, 'fixed_trial')).sum())
            row.update(stats(label+'_minus_start', current-control))
            row.update(stats(label+'_minus_short', current-short))
            row.update(stats(label+'_fixed_minus_short', fixed-short))
        yield row


def audit(folder):
    summary = []
    for name in NAMES:
        rows = group(read(folder/f'{name}.csv'))
        trials = group(read(folder/f'{name}_trials.csv'))
        expected = {(name, n, seed) for n in SIZES for seed in SEEDS}
        if set(trials) != expected or set(rows) != expected:
            raise ValueError('Unexpected split coverage')
        for n in SIZES:
            splits = [verify(trials[name,n,s], rows[name,n,s]) for s in SEEDS]
            for policy in POLICIES:
                summary.extend(summarize(name, n, policy, splits))
    path = folder/'summary.csv'
    if path.exists():
        actual = read(path)
        if len(actual) != len(summary):
            raise ValueError('Missing or extra summary rows')
        for a, b in zip(actual, summary):
            if set(a) != set(b):
                raise ValueError('Unexpected summary columns')
            for k, v in b.items():
                if isinstance(v, (float, np.floating)):
                    np.testing.assert_allclose(float(a[k]), v, rtol=1e-12, atol=1e-14)
                elif a[k] != str(v):
                    raise ValueError(f'Incorrect summary field {k}')
    else:
        with path.open('x', newline='') as dest:
            writer = csv.DictWriter(dest, fieldnames=summary[0])
            writer.writeheader()
            writer.writerows(summary)
    print('Verified paired trials, trajectory prefixes, controls and summary.')


def self_test():
    import power5
    rng = np.random.default_rng(442)
    x = rng.normal(size=(440, 4))
    y = rng.normal(size=(440, 3))
    seed = 157
    changed = y.copy()
    changed[np.random.default_rng(seed).permutation(len(y))[:200]] += 200.
    for name in NAMES:
        rows, trials = run(x, y, name, seed, 40)
        verify(trials, rows)
        old, _ = power5.run(x, y, name, seed, 40)
        for ref in old:
            match = next(r for r in rows if r['outer'] == CAPS[0] and r['p'] == ref['p']
                         and r['policy'] == ref['policy'])
            for k in ('trial', 'selected_start', 'val_rmse', 'test_rmse', 'selected_start_rmse'):
                np.testing.assert_equal(match[k], ref[k])
        other, trace = run(x, changed, name, seed, 40)
        if trials != trace:
            raise AssertionError('Held-out labels affected selection')
        for a, b in zip(rows, other, strict=True):
            for k in ('selected_start', 'trial', 'fixed_trial'):
                np.testing.assert_equal(a[k], b[k])
            for k in ('test_rmse', 'fixed_rmse', 'start_rmse', 'selected_start_rmse'):
                if b[k] < a[k]+150:
                    raise AssertionError('Expected different test scores')
        with np.testing.assert_raises(ValueError):
            verify(trials, [dict(r, fixed_trial=-1) for r in rows])
        with np.testing.assert_raises(ValueError):
            verify(trials[:-1], rows)
    print('Four-step v5 parity, label isolation and audit checks passed.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--check', action='store_true')
    action.add_argument('--audit', action='store_true')
    action.add_argument('--run', choices=NAMES)
    parser.add_argument('--cache', default='.cache')
    parser.add_argument('--out', type=Path, default=Path('results/power/path'))
    args = parser.parse_args()
    if args.check:
        self_test()
    elif args.audit:
        audit(args.out)
    else:
        study(args.out, args.cache, args.run)


if __name__ == '__main__':
    main()
