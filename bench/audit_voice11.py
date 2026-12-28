"""Audit paired voice experiments offline, optionally refitting selected models."""
import argparse
from collections import defaultdict
from math import isfinite, isclose
from pathlib import Path
from statistics import mean, stdev

import numpy as np

from audit_controlled import files
from audit_tuning import check, read
from fast_models import native_predict, queries
from repeated import load, partition
from residual_step import REDUCTION
from slope_search import fields
from tune import save
from voice11 import (ARMS, BASES, NAME, RUNS, VERSIONS, grid, models, voice9,
                     voice_prior)

POLICIES = ('independent', 'at_full')
ERRORS = ('rmse', 'nmse', 'mae')
LOG = ('pilot_target proposal accepted initial steps alternating correction_step final '
       'folded loading_l1 folded_l1 shared individual').split()
STEPS = (1., .5, .25, .125, 0.)


def diagnostic(r):
    if r['arm'] not in ('full', 'local'):
        check(all(r[k] == '' for k in LOG), 'Unexpected correction')
        return
    d = {k: float(r[k]) for k in LOG}
    check(all(isfinite(x) and x >= 0 for x in d.values()), 'Invalid diagnostic')
    check(d['accepted'] in STEPS and d['correction_step'] in STEPS and
          int(r['steps']) in (0, 1, 2), 'Step mismatch')
    check(d['proposal'] <= d['pilot_target'] and
          (d['accepted'] == 0) == (d['proposal'] == d['pilot_target']), 'Pilot bound')
    check(d['alternating'] <= d['initial'] and d['final'] <= d['initial'] and
          (d['final'] < d['initial'] if d['correction_step'] else
           d['final'] == d['alternating']), 'Final bound')
    if r['arm'] == 'local':
        check(d['shared'] == 0 and d['final'] == d['folded'] and
              d['loading_l1'] == d['folded_l1'], 'Local restriction')
    else:
        check(d['initial'] <= d['proposal'], 'Shared start bound')
        check(fusion_cost(r) >= -1e-8, 'Negative task fusion cost')


def fusion_cost(r):
    # At identical predictions only L1 and the task edges differ.
    saving = float(r['l1'])/REDUCTION*(float(r['folded_l1'])-float(r['loading_l1']))
    return saving+float(r['final'])-float(r['folded'])


def audit(tests, trace, version, base, profiles, missing):
    return check_grid(tests, trace, version, base, profiles, missing,
                      arms=ARMS, columns_log=LOG, validate=diagnostic, runs=RUNS)


def check_grid(tests, trace, version, base, profiles, missing, *,
               arms, columns_log, validate, runs):
    """Verify paired trials sharing the first three proposal diagnostics."""
    expected = set(range(base, base+runs))
    grid_rows, result = {}, {}
    columns = {'version', 'seed', 'n_train', 'n_val', 'arm', 'trial', 'validation',
               *fields(profiles[0]), *columns_log}
    for r in trace+tests:
        check(int(r['seed']) in expected and r['version'] == version and
              (int(r['n_train']), int(r['n_val'])) == (4111, 1174), 'Split mismatch')
    for r in trace:
        key = seed, arm, i = int(r['seed']), r['arm'], int(r['trial'])
        check(set(r) == columns and key not in grid_rows and arm in arms and
              0 <= i < len(profiles), 'Duplicate or invalid trial')
        check(all(float(r[k]) == v for k, v in fields(profiles[i]).items()),
              'Profile mismatch')
        check(0 <= float(r['validation']) < float('inf'), 'Invalid validation')
        validate(r)
        grid_rows[key] = r
    check(len(grid_rows) == runs*len(profiles)*len(arms), 'Incomplete grid')
    index = {}
    for seed in expected:
        for i in range(len(profiles)):
            full, local = [grid_rows[seed, arm, i] for arm in ('full', 'local')]
            check(all(full[k] == local[k] for k in columns_log[:3]), 'Unequal proposal')
        for arm in arms:
            index[seed, arm] = min(range(len(profiles)),
                                   key=lambda i: float(grid_rows[seed, arm, i]['validation']))
    for r in tests:
        key = seed, policy, arm = int(r['seed']), r['policy'], r['arm']
        check(set(r) == columns | {'policy', 'n_test', *ERRORS, 'undefined'} and
              key not in result and policy in POLICIES and arm in arms, 'Invalid test row')
        i = index[seed, 'full' if policy == 'at_full' else arm]
        check(all(r[k] == v for k, v in grid_rows[seed, arm, i].items()), 'Selection error')
        n = int(r['undefined'])
        check(int(r['n_test']) == 590 and 0 <= n < 42 and n == missing.setdefault(seed, n),
              'Invalid coverage')
        check(all(0 <= float(r[k]) < float('inf') for k in ERRORS) and
              float(r['mae']) <= float(r['rmse'])+1e-12, 'Invalid test error')
        result[key] = r
    check(len(result) == runs*len(POLICIES)*len(arms), 'Missing tests')
    for seed in expected:
        for arm in arms:
            a, b = (result[seed, p, arm] for p in POLICIES)
            if a['trial'] == b['trial']:
                check(all(a[k] == b[k] for k in ERRORS), 'Inconsistent repeated test')
    return result


def replay(data, version, row, profiles):
    """Rebuild the training graph, parameters, objective and test errors."""
    x, y = partition(*data, NAME, 'MMTPL', int(row['seed']))
    mod = voice9 if version == 'metric' else voice_prior
    extra = (y[0],) if version == 'metric' else ()
    study, val = mod.prepare(x[0], y[0], x[1])
    _, test = mod.acoustic_coordinates(x[0], x[2], *extra)
    p = profiles[int(row['trial'])]
    theta, log = models(study, p, {}, version, full_only=True)['full']
    validation = study.score(theta, queries(study.g, val), y[1])['rmse']
    q = queries(study.g, test)
    scores = study.score(theta, q, y[2])
    for k, v in dict(**log, **scores, validation=validation).items():
        check(isclose(v, float(row[k]), rel_tol=1e-10, abs_tol=1e-11),
              f"{version} {row['seed']} {k} replay failed")
    # This result is for diagnosis only. Selection is already frozen.
    n = np.array(list(map(len, y[2])))
    pred = native_predict(theta, q)+np.repeat(study.mu, n)
    square = (pred-np.concatenate(y[2]))**2
    mse = np.add.reduceat(square, np.r_[0, n.cumsum()[:-1]])/n
    var = np.array([v.var(ddof=1) if len(v) > 1 else 0. for v in y[2]])
    valid = var > 1e-15
    weight = n[valid].sum()
    return [dict(version=version, seed=row['seed'], task=i, n=int(n[i]), mse=mse[i],
                 variance=var[i], contribution=mse[i]*n[i]/(weight*var[i]) if valid[i] else '')
            for i in range(len(n))]


def check_tasks(items, selected):
    """Reconstruct all scores involving squared errors from the subject logs."""
    groups = defaultdict(dict)
    common = {}
    for r in items:
        version, seed, i = r['version'], int(r['seed']), int(r['task'])
        group = groups[version, seed]
        n, var, error = int(r['n']), float(r['variance']), float(r['mse'])
        check(0 <= i < 42 and i not in group and n > 0 and
              0 <= var < float('inf') and 0 <= error < float('inf'), 'Invalid task')
        check(common.setdefault((seed, i), (n, var)) == (n, var), 'Inconsistent task')
        group[i] = n, var, error, r['contribution']
    check(groups.keys() == selected.keys(), 'Task split mismatch')
    for key, group in groups.items():
        row = selected[key]
        check(len(group) == 42 and sum(x[0] for x in group.values()) == 590, 'Task coverage')
        total = sum(n for n, var, _, _ in group.values() if var > 1e-15)
        nmse, rmse, missing = 0., 0., 0
        for n, var, mse, value in group.values():
            rmse += n*mse**.5/590
            if var > 1e-15:
                check(isclose(float(value), n*mse/(total*var), rel_tol=1e-11), 'Task weight')
                nmse += float(value)
            else:
                check(value == '', 'Undefined task must remain blank')
                missing += 1
        check(isclose(nmse, float(row['nmse']), rel_tol=1e-10) and
              isclose(rmse, float(row['rmse']), rel_tol=1e-10) and
              missing == int(row['undefined']), 'Task aggregate mismatch')


def main(folder, cache, refit):
    profiles = list(grid(NAME))
    check(len(profiles) == 14, 'Unexpected grid size')
    missing, summary, costs = {}, [], []
    selected, tasks = {}, []
    data = voice_prior.transform(load(NAME, cache)) if refit else None
    for version in VERSIONS:
        groups = defaultdict(dict)
        for base in BASES:
            tests, trace = files(folder, f'{version}_{base}')
            rows = audit(tests, trace, version, base, profiles, missing)
            for (seed, policy, arm), r in rows.items():
                groups[policy, arm][seed] = r
        for seed, r in sorted(groups['independent', 'full'].items()):
            selected[version, seed] = r
            if refit:
                tasks.extend(replay(data, version, r, profiles))
            costs.append(dict(version=version, seed=seed, trial=r['trial'],
                              **{k: r[k] for k in LOG}, task_fusion=fusion_cost(r),
                              relative_l1=1-float(r['loading_l1'])/float(r['folded_l1']),
                              relative_loss=1-float(r['final'])/float(r['folded'])))
        for policy in POLICIES:
            for metric in ERRORS:
                def values(arm):
                    return [float(r[metric]) for _, r in sorted(groups[policy, arm].items())]
                full = values('full')
                both = sum(x < min(l, g) for x, l, g in
                           zip(full, values('local'), values('global'), strict=True))
                for arm in ARMS[:-1]:
                    other = values(arm)
                    delta = [a-b for a, b in zip(full, other, strict=True)]
                    summary.append(dict(version=version, policy=policy, metric=metric,
                                        control=arm, n=len(full), mean=mean(full), sd=stdev(full),
                                        reference=mean(other), delta=mean(delta),
                                        delta_sd=stdev(delta), wins=sum(x < 0 for x in delta),
                                        both=both, excluded=sum(missing.values())))
    path = folder/'tasks.csv'
    if refit or path.exists():
        check_tasks(tasks if refit else read(path), selected)
        if refit:
            save(path, tasks)
    save(folder/'summary.csv', summary)
    save(folder/'costs.csv', costs)
    print('Checked both pipelines, all profiles and paired selections.', len(costs),
          'selected full fits.', 'Replay passed.' if refit else '')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('--cache', default='.cache')
    parser.add_argument('--replay', action='store_true')
    args = parser.parse_args()
    main(args.folder, args.cache, args.replay)
