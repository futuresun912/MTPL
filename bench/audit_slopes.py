"""Replay per-arm TPE proposals and rebuild the paired MMTPL tables offline."""
from argparse import ArgumentParser
from collections import defaultdict
from dataclasses import replace
from itertools import product
from pathlib import Path
from statistics import mean, stdev

from audit_controlled import ERRORS, files
from audit_joint import COUNTS, audit as audit_previous
from audit_tuning import check
from controlled import NAMES, sampler
from slope_search import (ARMS, BASES, CONFIRM, PREFIX, RUNS, SEARCHES, distinct_profiles,
                          fields, profiles, propose)
from tune import save


def verify(tests, history, name, indices, sizes=None, step_study=False, distinct=False):
    train, val, test, tasks = sizes or COUNTS[name]
    options = list(profiles(name))
    searches = SEARCHES+('quarter',) if step_study else SEARCHES
    labels = ['start', 'offset_only']+[s+'_'+a for s, a in product(searches, ARMS)]
    if distinct:
        check(name == 'Computer' and not step_study, 'Unexpected distinct check')
        options, labels = list(distinct_profiles()), ['distinct_global']
        keys = {(p.strength, p.noise, p.factor, p.fusion, p.l1, p.rate, p.smooth)
                for p in (v.plan for v in options)}
        check(len(keys) == 14, 'Repeated global configuration')
    groups, winners, found = defaultdict(list), {}, {}
    check(len(options) == 14, 'Unexpected number of profiles')
    for r in history:
        seed, label = int(r['seed']), r['label']
        check(not set((*ERRORS, 'n_test', 'undefined')).intersection(r), 'Test data in trials')
        check((r['dataset'], int(r['n_train']), int(r['n_val'])) == (name, train, val),
              'Wrong dataset or fold sizes')
        check(0 <= float(r['validation']) < float('inf'), 'Invalid validation loss')
        if label == 'start':
            check(all(r[k] == '' for k in ('initial', 'final', 'steps', 'local_rms')),
                  'Raw control was fitted')
        else:
            check(0 <= float(r['final']) <= float(r['initial']) < float('inf') and
                  0 <= int(r['steps']) <= 3, 'Invalid objective or budget')
            rms = float(r['local_rms'])
            check(0 <= rms < float('inf') and (not label.endswith('_global') or rms == 0),
                  'Invalid local coefficients')
        groups[seed, label].append(r)
    check(set(groups) == set(product(indices, labels)), 'Missing seed or arm')
    for group in groups.values():
        check([int(r['trial']) for r in group] == list(range(14)), 'Invalid trial count or order')
    for (seed, label), group in groups.items():
        engine = sampler(seed) if label.startswith('tpe_') else None
        for i, (p, row) in enumerate(zip(options, group, strict=True)):
            if label == 'offset_only':
                p = replace(p, slope=0.)
            if label.startswith('quarter_'):
                p = replace(p, fraction=p.fraction/4)
                fixed = groups[seed, label.replace('quarter_', 'fixed_')][i]
                check(row['initial'] == fixed['initial'], 'Changed initial objective')
                if label == 'quarter_global':
                    check(all(row[k] == fixed[k] for k in row if k not in ('label', 'fraction')),
                          'Local step affected a global-only fit')
            if engine is not None:
                trial, p = propose(engine, p, i, name)
                if i < PREFIX:
                    fixed = groups[seed, label.replace('tpe_', 'fixed_')][i]
                    check(all(row[k] == fixed[k] for k in row if k != 'label'), 'Changed prefix')
                engine.tell(trial, float(row['validation']))
            check(all(float(row[k]) == v for k, v in fields(p).items()), 'Inconsistent profile')
        winners[seed, label] = min(group, key=lambda r: float(r['validation']))
    coverage = {}
    for row in tests:
        seed = int(row['seed'])
        key = seed, row['label']
        check(key in winners and key not in found, 'Duplicate or unexpected winner')
        check(all(row[k] == v for k, v in winners[key].items()), 'Wrong validation minimum')
        check(int(row['n_test']) == test and all(0 <= float(row[k]) < float('inf') for k in ERRORS),
              'Invalid test record')
        omitted = int(row['undefined'])
        check(coverage.setdefault(seed, omitted) == omitted and 0 <= omitted < tasks and
              (name == 'Computer' or omitted == 0), 'Inconsistent variance coverage')
        found[key] = row
    check(found.keys() == winners.keys(), 'Missing test rows')
    for (s, label), row in found.items():
        if label == 'quarter_global':
            check(all(row[k] == found[s, 'fixed_global'][k] for k in ERRORS),
                  'Quarter-step control changed global predictions')
    return found


def summaries(data, name, batch, seeds):
    searches = SEARCHES+('quarter',) if batch in (*CONFIRM, 'confirmation') else SEARCHES
    for search, metric in product(searches, ERRORS):
        arm = search+'_full'
        controls = [search+'_global', search+'_local', 'start', 'offset_only',
                    'v7_full', 'v7_global', 'v7_local']
        if name == 'Computer':
            controls.append('distinct_global')
        if search != 'fixed':
            controls.append('fixed_full')

        def error(s, label):
            return float(data[s, label][metric])

        x = [error(s, arm) for s in seeds]
        both = [s for s in seeds if all(error(s, arm) < error(s, k) for k in controls[:2])]
        # Parkinsons already has 14 unique global profiles in its matched search.
        alternative = 'distinct_global' if name == 'Computer' else controls[0]
        strict = [s for s in seeds if error(s, arm) < min(error(s, alternative), error(s, controls[1]))]
        row = dict(dataset=name, batch=batch, search=search, metric=metric, n=len(seeds),
                   average=mean(x), sd=stdev(x), beats_both=len(both),
                   also_beats_start=sum(error(s, arm) < error(s, 'start') for s in both),
                   beats_distinct=len(strict),
                   distinct_and_start=sum(error(s, arm) < error(s, 'start') for s in strict),
                   excluded=sum(int(data[s, arm]['undefined']) for s in seeds) if metric=='nmse' else 0,
                   late_winners=sum(int(data[s, arm]['trial']) >= PREFIX for s in seeds))
        for control in controls:
            y = [error(s, control) for s in seeds]
            diff = [a-b for a, b in zip(x, y, strict=True)]
            yield dict(**row, control=control, reference=mean(y), delta=mean(diff),
                       sd_delta=stdev(diff), wins=sum(v < 0 for v in diff), ties=diff.count(0.))


def audit(root):
    rows = []
    for name in NAMES:
        data, all_seeds = {}, []
        for base in BASES+CONFIRM:
            indices = list(range(base, base+RUNS))
            stem = f'{name}_{base}'
            old = audit_previous(*files(root/'v7'/'matched', stem), name, indices)
            new = verify(*files(root, stem), name, indices, step_study=base in CONFIRM)
            if name == 'Computer':
                new.update(verify(*files(root/'distinct', stem), name, indices, distinct=True))
                for s in indices:
                    check(new[s, 'distinct_global']['undefined'] == new[s, 'start']['undefined'],
                          'Distinct control coverage changed')
                    check(float(new[s, 'distinct_global']['validation']) <=
                          float(new[s, 'fixed_global']['validation']), 'Missing matched profile')
            for s in indices:
                check(new[s, 'start']['undefined'] == old[s, 'full']['undefined'], 'Changed coverage')
                for part in ARMS:
                    new[s, 'v7_'+part] = old[s, part]
            rows.extend(summaries(new, name, base, indices))
            data.update(new)
            all_seeds.extend(indices)
        cut = len(BASES)*RUNS
        rows.extend(summaries(data, name, 'initial', all_seeds[:cut]))
        rows.extend(summaries(data, name, 'confirmation', all_seeds[cut:]))
        rows.extend(summaries(data, name, 'all', all_seeds))
    save(root/'summary.csv', rows)
    print(f'Checked 160 splits, 480 TPE histories and {len(rows)} paired summaries.')


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    audit(parser.parse_args().root)
