"""Audit v12 validation, refit at a fixed index, and isolate the historical stress case."""
from argparse import ArgumentParser
from collections import defaultdict
from math import isclose, isfinite
from pathlib import Path
from statistics import mean, median, stdev

import numpy as np

from audit_controlled import files
from audit_tuning import check, read
from audit_voice11 import ERRORS, POLICIES, STEPS, check_grid, check_tasks
from fast_models import native_predict, queries
from repeated import load, partition
from residual_step import grid
from tune import save
from voice12 import (ARMS, BASES, LOG, NAME, RUNS, STRESS, VERSIONS, models,
                     repeated_scores, voice9, voice_prior)

ANALYZE = ('v11', 'no_stabilization', 'local', 'full')


def diagnostic(r):
    if r['arm'] not in ('full', 'local'):
        check(all(r[k] == '' for k in LOG), 'Unexpected refinement fields')
        return
    v = {k: float(r[k]) for k in LOG}
    check(all(isfinite(a) and a >= 0 for a in v.values()), 'Invalid log')
    check(v['accepted'] in STEPS and v['adjustment'] in STEPS and
          v['proposal'] <= v['pilot'] and
          (v['accepted'] == 0) == (v['proposal'] == v['pilot']), 'Incorrect pilot')
    check(v['scale'] > 0 and v['initial'] <= v['unbalanced']*(1+1e-12) and
          int(r['steps']) in range(3) and v['alternating'] <= v['initial'],
          'Incorrect balancing or alternating fit')
    check(v['final'] < v['initial'] if v['adjustment'] else v['final'] == v['alternating'],
          'Incorrect correction bound')
    check(0 <= int(r['repeated_tasks']) <= 42 and v['center_error'] <= 1e-8,
          'Invalid concentration or projection')
    if r['arm'] == 'local':
        check(v['shared'] == 0, 'Task row changed')
    else:
        check(v['unbalanced'] <= v['proposal'], 'Invalid shared start')


def replay(data, version, seed, by_arm, profiles, *, fit_models=models, analyze=ANALYZE):
    """Refit a single profile, keeping all arms at full's validation choice."""
    x, y = partition(*data, NAME, 'MMTPL', seed)
    mod = voice9 if version == 'metric' else voice_prior
    extra = (y[0],) if version == 'metric' else ()
    study, val = mod.prepare(x[0], y[0], x[1])
    _, test = mod.acoustic_coordinates(x[0], x[2], *extra)
    qv, qt = queries(study.g, val), queries(study.g, test)
    trial = int(by_arm['full']['trial'])
    group = fit_models(study, profiles[trial], {}, version)
    n = np.array(list(map(len, y[2])))
    var = np.array([a.var(ddof=1) for a in y[2]])
    mass = repeated_scores(study.g.ys)[0]
    total = n[var > 1e-15].sum()
    records = []
    for arm, row in by_arm.items():
        theta, log = group[arm]
        validation = study.score(theta, qv, y[1])['rmse']
        scores = study.score(theta, qt, y[2])
        for key, value in dict(validation=validation, **log, **scores).items():
            check(isclose(value, float(row[key]), rel_tol=1e-10, abs_tol=1e-11),
                  f'{version} {seed} {arm} {key} replay failed')
        if arm not in analyze:
            continue
        pred = native_predict(theta, qt)+np.repeat(study.mu, n)
        errors = pred-np.concatenate(y[2])
        start = np.r_[0, n.cumsum()[:-1]]
        mse = np.add.reduceat(errors**2, start)/n
        mae = np.add.reduceat(abs(errors), start)/n
        for i in range(len(n)):
            records.append(dict(version=version, seed=seed, arm=arm, trial=trial, task=i,
                                n=n[i], weight=mass[i], mse=mse[i], mae=mae[i], variance=var[i],
                                contribution=(n[i]*mse[i]/(total*var[i]) if var[i] > 1e-15 else '')))
    return records


def subject_summary(items, selected, *, analyze=ANALYZE):
    """Check task reconstruction separately from the independently tuned scores."""
    reference, result = {}, []
    check(set(r['arm'] for r in items) == set(analyze), 'Task arms')
    for arm in analyze:
        records = [r for r in items if r['arm'] == arm]
        chosen = {k: rows[arm] for k, rows in selected.items()}
        check_tasks(records, chosen)
        groups = defaultdict(list)
        for r in records:
            key = r['version'], int(r['seed'])
            j, n = int(r['task']), int(r['n'])
            meta = n, float(r['variance']), float(r['weight'])
            check(reference.setdefault((key[1], j), meta) == meta and 0 <= meta[2] <= 1,
                  'Arms or pipelines have different tasks')
            check(int(r['trial']) == int(chosen[key]['trial']) and
                  0 <= float(r['mae']) <= float(r['mse'])**.5+1e-12, 'Task MAE or profile')
            groups[key].append(r)
        for key, rows in sorted(groups.items()):
            t, seed = key
            mae = sum(int(r['n'])*float(r['mae']) for r in rows)/590
            check(isclose(mae, float(chosen[key]['mae']), rel_tol=1e-10), 'Task MAE')
            high = [r for r in rows if float(r['weight']) > 0]
            check(len(high) == int(selected[key]['full']['repeated_tasks']), 'Concentration')
            num, den = [sum(int(r['n'])*float(r[k]) for r in rows) for k in ('mse', 'variance')]
            result.append(dict(version=t, seed=seed, arm=arm, stress=int(seed == STRESS),
                               pooled=num/den, concentrated=len(high),
                               mae_concentrated=mean(float(r['mae']) for r in high) if high else '',
                               max_contribution=max(float(r['contribution']) for r in rows
                                                    if r['contribution'] != '')))
    return result


def summarize(rows, version, batch, *, arms=ARMS):
    seeds = sorted({s for s, _, _ in rows})
    out = []
    for policy in POLICIES:
        for metric in ERRORS:
            def values(arm):
                return [float(rows[s, policy, arm][metric]) for s in seeds]
            current = values('full')
            both = sum(f < min(g, l) for f, g, l in
                       zip(current, values('global'), values('local'), strict=True))
            for arm in arms[:-1]:
                other = values(arm)
                delta = [f-c for f, c in zip(current, other, strict=True)]
                out.append(dict(version=version, batch=batch, policy=policy, metric=metric,
                                control=arm, n=len(seeds), mean=mean(current),
                                sd=stdev(current) if len(seeds) > 1 else '', median=median(current),
                                reference=mean(other), delta=mean(delta), wins=sum(x < 0 for x in delta),
                                delta_sd=stdev(delta) if len(seeds) > 1 else '', both=both,
                                excluded=sum(int(rows[s, policy, 'full']['undefined']) for s in seeds)))
    return out


def main(folder, cache, bases, refit):
    profiles = list(grid(NAME))
    check(len(profiles) == 14, 'Expected fourteen profiles')
    data = voice_prior.transform(load(NAME, cache)) if refit else None
    summary, missing, selected, records = [], {}, {}, []
    for version in VERSIONS:
        fresh = {}
        for base in bases:
            stress = base == STRESS
            stem = ('stress_' if stress else '')+f'{version}_{base}'
            tests, history = files(folder, stem)
            rows = check_grid(tests, history, version, base, profiles, missing, arms=ARMS,
                              columns_log=LOG, validate=diagnostic, runs=1 if stress else RUNS)
            if not stress:
                fresh.update(rows)
            summary.extend(summarize(rows, version, 'stress' if stress else base))
            for seed in sorted({s for s, _, _ in rows}):
                group = {arm: rows[seed, 'at_full', arm] for arm in ARMS}
                selected[version, seed] = group
                if refit:
                    records.extend(replay(data, version, seed, group, profiles))
        if fresh:
            summary.extend(summarize(fresh, version, 'fresh'))
    # Batch-specific replay supports parallel, disjoint output files.
    if refit:
        for base in bases:
            subset = [r for r in records if base <= r['seed'] < base+(1 if base == STRESS else RUNS)]
            save(folder/f'tasks_{base}.csv', subset)
    paths = [folder/f'tasks_{base}.csv' for base in bases]
    if refit or any(p.exists() for p in paths):
        records = [r for p in paths for r in read(p)]
        groups = subject_summary(records, selected)
        if len(bases) > 1:
            save(folder/'diagnostics.csv', groups)
    if len(bases) > 1:
        save(folder/'summary.csv', summary)
    print(f'Checked {len(selected)} paired six-arm profiles and {len(records)} subject rows.',
          'Replay passed.' if refit else '')


if __name__ == '__main__':
    ap = ArgumentParser(description=__doc__)
    ap.add_argument('folder', type=Path)
    ap.add_argument('--cache', default='.cache')
    ap.add_argument('--replay', action='store_true')
    ap.add_argument('--base', type=int, choices=(*BASES, STRESS))
    args = ap.parse_args()
    main(args.folder, args.cache, [args.base] if args.base else (*BASES, STRESS), args.replay)
