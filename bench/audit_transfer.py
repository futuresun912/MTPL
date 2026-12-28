"""Audit the MMTPL transfer study and rebuild summary.csv from logs alone."""
from argparse import ArgumentParser
from collections import defaultdict
from itertools import product
from pathlib import Path
from statistics import mean, stdev

from audit_controlled import ERRORS, files
from audit_joint import COUNTS
from audit_tuning import check, read
from residual_step import grid
from slope_search import fields
from transfer import BASES, RUNS
from transfer_step import FIELDS, LABELS
from tune import save

CASES = (('Computer', 'residual'), ('Parkinsons', 'residual'), ('Parkinsons', 'metric'))
POLICIES = ('independent', 'at_full')
BACKTRACK = (0., .125, .25, .5, 1.)
LOCAL = ('v9_local', 'local', 'local_fold')
GLOBAL = ('v9_global', 'global')
LOG = {'dataset', 'version', 'seed', 'n_train', 'n_val', 'label', 'trial', 'validation',
       *FIELDS, 'local_rms', 'task_rms'}
TEST = {'selection', 'n_test', 'undefined', *ERRORS}


def diagnostics(r):
    arm = r['label']
    first, proposed, last = (float(r[k]) for k in ('initial', 'proposal', 'final'))
    step, center, steps = float(r['fraction_used']), float(r['centered']), int(r['steps'])
    check(0 <= last <= proposed <= first < float('inf') and 0 <= steps <= 2,
          'Invalid objective or step count')
    check(step in BACKTRACK and center in BACKTRACK and (step > 0) == (proposed < first),
          'Invalid backtracking')
    check((center == 0 or last < proposed) and (steps > 0 or center > 0 or last == proposed),
          'Inconsistent final objective')
    if arm == 'proposal':
        check(steps == center == 0 and last == proposed, 'Fitted raw proposal')
    if arm == 'v9_global':
        check(step == 0, 'Unexpected v9 global proposal')
    local, task = float(r['local_rms']), float(r['task_rms'])
    task_only = arm in GLOBAL or (arm == 'proposal' and step == 0)
    check(0 <= local < float('inf') and 0 <= task < float('inf') and
          (not task_only or local == 0) and (arm not in LOCAL or task == 0),
          'Invalid or unrestricted coefficient norm')


def shared(name, rows):
    """Check common pilot losses within each parameterization and reused fits."""
    for arms in (LOCAL, set(LABELS)-set(LOCAL)):
        check(len({rows[a]['initial'] for a in arms}) == 1, 'Different starting losses')
    source = 'v9' if name == 'Parkinsons' else 'full'
    keys = ('proposal', 'fraction_used')
    check(all(rows[source][k] == rows['proposal'][k] for k in keys), 'Proposal mismatch')
    if name == 'Parkinsons':
        check(rows['full']['local_rms'] == rows['v9']['local_rms'], 'Changed local coefficients')
        for arm in ('global', 'local'):
            a, b = rows[arm], rows['v9_'+arm]
            check(all(a[k] == b[k] for k in a if k != 'label'), 'Changed v9 control')
        for arm, old in [('full', 'v9'), ('local_fold', 'v9_local')]:
            check(all(rows[arm][k] == rows[old][k] for k in (*keys, 'steps')),
                  'Changed shared refinement')


def verify(tests, history, name, version, seeds):
    train, val, test, tasks = COUNTS[name]
    options = [fields(p) for p in grid(name)]
    check(len(options) == len({tuple(p.items()) for p in options}) == 14, 'Invalid profile grid')
    columns = LOG | options[0].keys()
    groups = defaultdict(list)
    for r in history:
        check(r.keys() == columns and None not in r.values(), 'Invalid trial fields or test leakage')
        i = int(r['trial'])
        check(r['dataset'] == name and r['version'] == version and
              (int(r['n_train']), int(r['n_val'])) == (train, val), 'Wrong split')
        check(0 <= i < 14 and all(float(r[k]) == v for k, v in options[i].items()),
              'Changed trial or profile')
        check(0 <= float(r['validation']) < float('inf'), 'Invalid validation RMSE')
        diagnostics(r)
        groups[int(r['seed']), r['label']].append(r)
    check(groups.keys() == set(product(seeds, LABELS)), 'Missing or unknown validation arm')
    winners = {}
    for key, rows in groups.items():
        check([int(r['trial']) for r in rows] == list(range(14)), 'Wrong trial count or order')
        winners[key] = min(range(14), key=lambda i: float(rows[i]['validation']))
    for s, i in product(seeds, range(14)):
        shared(name, {a: groups[s, a][i] for a in LABELS})

    found, coverage, scores = {}, {}, {}
    for r in tests:
        check(r.keys() == columns | TEST and None not in r.values(), 'Invalid test fields')
        seed, arm, policy = int(r['seed']), r['label'], r['selection']
        key = seed, arm, policy
        check(key not in found and (seed, arm) in groups and policy in POLICIES,
              'Duplicate or unknown test result')
        i = winners[seed, arm if policy == 'independent' else 'full']
        check(all(r[k] == v for k, v in groups[seed, arm][i].items()), 'Wrong validation choice')
        check(int(r['n_test']) == test and all(0 <= float(r[k]) < float('inf') for k in ERRORS),
              'Invalid test size or score')
        check(float(r['mae']) <= float(r['rmse'])+1e-12, 'MAE exceeds weighted RMSE')
        omitted = int(r['undefined'])
        check(coverage.setdefault(seed, omitted) == omitted and 0 <= omitted < tasks, 'Inconsistent NMSE coverage')
        # The two unchanged Parkinsons controls are also scored under their old names.
        model = arm.removeprefix('v9_') if name == 'Parkinsons' else arm
        values = tuple(r[k] for k in ERRORS)
        check(scores.setdefault((seed, model, i), values) == values, 'Inconsistent re-scoring')
        found[key] = r
    check(found.keys() == set(product(seeds, LABELS, POLICIES)), 'Missing test results')
    return found


def summaries(name, version, seeds, results):
    for policy, metric in product(POLICIES, ERRORS):
        values = {a: [float(results[s, a, policy][metric]) for s in seeds] for a in LABELS}
        full = values['full']
        both = sum(x < min(y, z) for x, y, z in zip(full, values['global'], values['local_fold']))
        for arm, ref in values.items():
            if arm != 'full':
                yield dict(dataset=name, version=version, selection=policy, metric=metric,
                           control=arm, n=len(full), average=mean(full), sd=stdev(full),
                           reference=mean(ref), wins=sum(x < y for x, y in zip(full, ref)),
                           both=both, excluded=sum(int(results[s, 'full', policy]['undefined'])
                                                   for s in seeds) if metric == 'nmse' else 0)


def audit(folder):
    output, count = [], 0
    seeds = [base+i for base in BASES for i in range(RUNS)]
    check(len(seeds) == len(set(seeds)) == 80, 'Wrong seed schedule')
    covered, full = {}, {}
    for name, version in CASES:
        results = {}
        for base in BASES:
            stem = f'{name}_{base}'
            tests, history = files(folder/version, stem)
            try:
                results.update(verify(tests, history, name, version, range(base, base+RUNS)))
            except ValueError as e:
                raise ValueError(f'{version}/{stem}: {e}') from e
            count += len(history)
        for s in seeds:
            row = results[s, 'full', 'independent']
            check(covered.setdefault((name, s), row['undefined']) == row['undefined'],
                  'Inconsistent cross-variant NMSE coverage')
            full[name, version, s] = row
        output.extend(summaries(name, version, seeds, results))
    if (folder/'replay.csv').exists():
        from math import isclose
        for r in read(folder/'replay.csv'):
            key = r['dataset'], r['version'], int(r['seed'])
            check(key in full, 'Unexpected or duplicate refit')
            row = full.pop(key)
            check(r['trial'] == row['trial'] and r['undefined'] == row['undefined'] and
                  int(r['tasks']) == COUNTS[key[0]][-1] and
                  all(isclose(float(r[k]), float(row[k]), rel_tol=1e-10, abs_tol=1e-11)
                      for k in ERRORS), 'Inconsistent refit')
        check(not full, 'Missing refit')
    path = folder/'summary.csv'
    if path.exists():
        check(read(path) == [{k: str(v) for k, v in r.items()} for r in output],
              'Saved summary mismatch')
    else:
        save(path, output)
    print(f'Checked {count:,} candidate records and {len(output)} paired summaries.')


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    audit(parser.parse_args().folder)
