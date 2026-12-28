"""Audit residual-study CSVs without the raw datasets or native libraries."""
from argparse import ArgumentParser
from collections import defaultdict
from itertools import product
from pathlib import Path
from statistics import mean, stdev

from audit_controlled import ERRORS, files
from audit_joint import COUNTS
from audit_tuning import check, read
from residual_replay import ARMS as REPLAY
from residual_step import LABELS
from residual_study import BASES, RUNS, candidates
from slope_search import distinct_profiles, fields
from tune import save

OLD = ('start', 'full', 'global', 'local')
BACKTRACK = (0., .125, .25, .5, 1.)


def verify(tests, history, name, version, seeds):
    train, val, test, tasks = COUNTS[name]
    options = candidates(name, version)
    labels = OLD if version == 'v8' else LABELS
    distinct = name == 'Computer' and version == 'v8'
    alt = list(distinct_profiles()) if distinct else options
    groups, winners = defaultdict(list), {}
    for r in history:
        label, i = r['label'], int(r['trial'])
        check(r['version'] == version and r['dataset'] == name and
              (int(r['n_train']), int(r['n_val'])) == (train, val), 'Invalid fold')
        check(not set((*ERRORS, 'n_test', 'undefined')).intersection(r), 'Test data in trials')
        check(0 <= i < 14 and 0 <= float(r['validation']) < float('inf'), 'Invalid score or trial')
        p = (alt if label == 'global' else options)[i]
        check(all(float(r[k]) == v for k, v in fields(p).items()), 'Changed configuration')
        if label == 'start':
            check(all(r[k] == '' for k in ('initial', 'final', 'steps', 'local_rms')),
                  'Unexpected start diagnostics')
        else:
            limit = 3 if version == 'v8' else 2
            check(0 <= float(r['final']) <= float(r['initial']) < float('inf') and
                  0 <= int(r['steps']) <= limit, 'Invalid loss or iteration count')
            rms = float(r['local_rms'])
            check(0 <= rms < float('inf') and (label != 'global' or rms == 0), 'Bad restriction')
            if version != 'v8':
                check(float(r['final']) <= float(r['fitted']) <= float(r['proposal'])
                      <= float(r['initial']), 'Nonmonotone target steps')
                step, center = float(r['fraction_used']), float(r['centered'])
                check(step in BACKTRACK and center in BACKTRACK, 'Invalid step')
                check((step > 0) == (float(r['proposal']) < float(r['initial'])) and
                      (center > 0) == (float(r['final']) < float(r['fitted'])), 'Bad acceptance')
                check(0 <= float(r['gain_mean']) <= 1 and 0 <= float(r['gain_sd']) <= .5,
                      'Invalid task gains')
                if label in ('plain', 'global'):
                    check(step == 0, 'Unexpected residual step')
                if label in ('local', 'proposal', 'uncentered'):
                    check(center == 0, 'Unexpected centering')
                if label == 'proposal':
                    check(int(r['steps']) == 0 and r['proposal'] == r['final'], 'Extra fit')
        groups[int(r['seed']), label].append(r)
    check(set(groups) == set(product(seeds, labels)), 'Missing seed or arm')
    for key, rows in groups.items():
        check([int(r['trial']) for r in rows] == list(range(14)), 'Incomplete trial grid')
    if version != 'v8':
        for seed in seeds:
            for a, b in [('local', 'local_shift'), ('uncentered', 'full'), ('proposal', 'full')]:
                cols = ('initial', 'proposal', 'fraction_used', 'gain_mean', 'gain_sd')
                if a != 'proposal':
                    cols += ('steps', 'fitted')
                for x, y in zip(groups[seed, a], groups[seed, b], strict=True):
                    check(all(x[k] == y[k] for k in cols), 'Inconsistent shared fit')
    coverage = {}
    for row in tests:
        seed, label = int(row['seed']), row['label']
        key = seed, label
        check(key in groups and key not in winners, 'Duplicate or unknown test result')
        winner = min(groups[key], key=lambda r: float(r['validation']))
        check(all(row[k] == v for k, v in winner.items()), 'Wrong validation choice')
        check(int(row['n_test']) == test and all(0 <= float(row[k]) < float('inf')
              for k in ERRORS), 'Invalid test score')
        u = int(row['undefined'])
        check(coverage.setdefault(seed, u) == u and 0 <= u < tasks and
              (name == 'Computer' or u == 0), 'Inconsistent NMSE coverage')
        winners[key] = row
    check(winners.keys() == groups.keys(), 'Missing test result')
    return winners


def paired(rows, winners, name, version, seeds):
    labels = REPLAY+(('fixed_gain',) if name == 'Parkinsons' else ())
    found = {}
    for r in rows:
        seed, label = int(r['seed']), r['label']
        key = seed, label
        check(key not in found and seed in seeds and label in labels, 'Duplicate or unknown replay')
        full = winners[seed, 'full']
        check(all(r[k] == full[k] for k in ('trial', 'dataset', 'version', 'validation', 'undefined'))
              and r['version'] == version and r['dataset'] == name, 'Wrong replay index')
        check(all(0 <= float(r[k]) < float('inf') for k in ERRORS), 'Invalid replay score')
        if label != 'fixed_gain' and r['trial'] == winners[key]['trial']:
            check(all(r[k] == winners[key][k] for k in ERRORS), 'Replay disagreement')
        found[key] = r
    check(set(found) == set(product(seeds, labels)), 'Incomplete replay')
    return found


def summaries(name, version, batch, seeds, data, mode):
    labels = sorted(k for s, k in data if s == seeds[0] and k != 'full')
    local = 'local' if version == 'v8' else 'local_shift'
    for metric in ERRORS:
        def values(label):
            return [float(data[s, label][metric]) for s in seeds]

        full = values('full')
        both = [a < min(b, c) for a, b, c in zip(full, values('global'), values(local))]
        start = 'start' if version == 'v8' else 'proposal'
        triple = sum(win and a < b for win, a, b in zip(both, full, values(start)))
        excluded = sum(int(data[s, 'full']['undefined']) for s in seeds) if metric == 'nmse' else 0
        for label in labels:
            ref = values(label)
            diff = [a-b for a, b in zip(full, ref)]
            yield dict(dataset=name, version=version, batch=batch, selection=mode, n=len(full),
                       metric=metric, average=mean(full), sd=stdev(full), excluded=excluded,
                       both=sum(both), triple=triple, control=label, reference=mean(ref),
                       delta=mean(diff), sd_delta=stdev(diff), wins=sum(v < 0 for v in diff),
                       ties=diff.count(0))


def audit(folder):
    output, count = [], 0
    for name in ('Computer', 'Parkinsons'):
        data = {}
        versions = ['v8', 'residual']+(['metric'] if name == 'Parkinsons' else [])
        for version in versions:
            results, matches = {}, {}
            root = folder/version
            for base in BASES:
                seeds = list(range(base, base+RUNS))
                stem = f'{name}_{base}'
                tests, history = files(root, stem)
                count += len(history)
                winners = verify(tests, history, name, version, seeds)
                if version != 'v8':
                    matches.update(paired(read(root/(stem+'_paired.csv')), winners, name,
                                          version, seeds))
                    for seed in seeds:
                        row = winners[seed, 'full']
                        for old in versions[:versions.index(version)]:
                            prev = data[old][seed, 'full']
                            check(row['undefined'] == prev['undefined'], 'Changed coverage')
                            winners[seed, old+'_full'] = prev
                results.update(winners)
            data[version] = results
            for batch, bases in [('first', BASES[:2]), ('second', BASES[2:]), ('all', BASES)]:
                seeds = [base+i for base in bases for i in range(RUNS)]
                output.extend(summaries(name, version, batch, seeds, results, 'independent'))
                if matches:
                    output.extend(summaries(name, version, batch, seeds, matches, 'at_full'))
    path = folder/'summary.csv'
    if path.exists():
        check(read(path) == [{k: str(v) for k, v in row.items()} for row in output],
              'Saved summary mismatch')
    else:
        save(path, output)
    print(f'Checked {count:,} candidate records, {3*RUNS*len(BASES)} fixed-index replays '
          f'and {len(output)} paired summaries.')


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    audit(parser.parse_args().folder)
