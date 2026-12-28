"""Rebuild the MMTPL two-level comparison from validation and test logs."""
from argparse import ArgumentParser
from collections import defaultdict
from dataclasses import asdict
from math import isclose, isfinite
from pathlib import Path
from statistics import mean, stdev

from audit_controlled import ERRORS, audit as audit_old, files, seeds
from audit_levels import verify
from audit_tuning import check
from joint_levels import BORROW, NAMES, NEW, batches, grid, loss, parts
from robust_checks import selection
from tune import save

COUNTS = {'Computer': (2660, 760, 380, 190), 'Parkinsons': (4111, 1174, 590, 42),
          'WQ': (11872, 3392, 1696, 16)}
FROZEN = ('frozen_global', 'frozen_local')
LEVELS = ('full', 'global', 'local')


def audit(rows, history, name, expected, mapped=False):
    train, val, test, tasks = COUNTS[name]
    settings = list(grid(name))
    check(len(settings) == 14 and len({(p.strength, p.noise, p.residual)
                                      for p, _, _ in settings}) == 14, 'Bad plan set')
    groups = defaultdict(list)
    scales = {}
    for r in history:
        check(not set(ERRORS).intersection(r), 'Test errors in validation trace')
        s, a, i = int(r['seed']), r['part'], int(r['trial'])
        check((r['dataset'], int(r['mapped']), int(r['n_train']), int(r['n_val'])) ==
              (name, int(mapped), train, val), 'Split or setting mismatch')
        check(0 <= i < len(settings), 'Unknown trial')
        p, rule, fraction = settings[i]
        check(r['scale_rule'] == rule and all(float(r[k]) == v for k, v in asdict(p).items()),
              'Wrong profile')
        check(float(r['fraction']) == (1. if a.startswith('undamped') else fraction),
              'Wrong relaxation')
        scale = float(r['train_scale'])
        check(scales.setdefault(s, scale) == scale and isfinite(scale) and
              (scale > 0 if name == 'WQ' else scale == 0), 'Wrong response scale')
        metrics = {k: float(r['val_'+k]) for k in ERRORS}
        check(all(isfinite(v) and v >= 0 for v in metrics.values()) and
              isclose(loss(name, metrics, scale), float(r['validation']), rel_tol=1e-14),
              'Invalid validation value')
        if a in ('start', 'linear'):
            check(all(r[k] == '' for k in ('initial', 'final', 'steps', 'local_rms')),
                  'Fitted raw control')
        else:
            check(0 <= float(r['final']) <= float(r['initial']) < float('inf') and
                  0 <= int(r['steps']) <= p.params().outer, 'Invalid objective or steps')
            rms = float(r['local_rms'])
            check(0 <= rms < float('inf') and (a != 'global' or rms == 0), 'Bad local norm')
        groups[s, a].append(r)
    check(set(groups) == {(s, a) for s in expected for a in parts(name)}, 'Incomplete grid')
    winners = {}
    for key, group in groups.items():
        check([int(r['trial']) for r in group] == list(range(14)), 'Trial count or order')
        winners[key] = min(group, key=lambda r: float(r['validation']))
    if name == 'Computer':
        for s in expected:
            for a, b in [('full', 'undamped'), ('local', 'undamped_local')]:
                for x, y in zip(groups[s, a], groups[s, b], strict=True):
                    if float(x['fraction']) == 1.:
                        check(all(y[k] == v for k, v in x.items() if k != 'part'),
                              'Unexpected difference at unit step')
    labels = (*parts(name), *BORROW, *FROZEN)
    found, coverage, repeated = {}, {}, {}
    for r in rows:
        s, label = int(r['seed']), r['label']
        check((s, label) not in found and s in expected and label in labels, 'Unexpected test row')
        arm, source = ('full', 'full') if label in FROZEN else BORROW.get(label, (label, label))
        i = int(winners[s, source]['trial'])
        check(all(r[k] == v for k, v in groups[s, arm][i].items()), 'Wrong validation index')
        check(int(r['n_test']) == test and all(0 <= float(r[k]) < float('inf') for k in ERRORS),
              'Invalid test data')
        omitted = int(r['undefined'])
        check(coverage.setdefault(s, omitted) == omitted and 0 <= omitted < tasks and
              (name == 'Computer' or omitted == 0), 'Unexpected NMSE coverage')
        if label not in FROZEN:
            values = tuple(r[k] for k in ERRORS)
            check(repeated.setdefault((s, arm, i), values) == values, 'Inconsistent re-scoring')
        found[s, label] = r
    check(set(found) == {(s, a) for s in expected for a in labels}, 'Missing test records')
    return found


def previous(root, name, batch, mapped):
    folder = root/'previous'
    expected = seeds([batch])
    if name == 'WQ':
        rows, trace = files(folder/'water', f'sqrt_{batch}')
        selection(trace, name, expected, 14)
        old = verify(rows, trace, expected, 14, False)
        return {(s, a): v for (s, a, _), v in old.items()}
    path = folder/('mapped' if mapped else 'matched')
    return audit_old(*files(path, f'MMTPL_{name}_{batch}'), 'MMTPL', name, expected, mapped=mapped)


def read_batch(root, name, base, mapped, controls):
    path = root/('mapped' if mapped else 'matched')
    new = audit(*files(path, f'{name}_{base}'), name, seeds([base]), mapped)
    if controls:
        old = previous(root, name, base, mapped)
        for s in seeds([base]):
            for a in LEVELS:
                v, w = old[s, a], new[s, a]
                check(w['undefined'] == v['undefined'], 'Coverage mismatch with previous study')
                if name == 'WQ':
                    check(w['train_scale'] == v['train_scale'], 'WQ training scale changed')
                new[s, 'old_'+a] = v
                # A sensitivity check at twice the search budget. Break ties in favor of old.
                new[s, 'union_'+a] = min((v, w), key=lambda r: float(r['validation']))
            if name != 'WQ':
                for a in ('start', 'linear'):
                    check(all(isclose(float(old[s, a][k]), float(new[s, a][k]),
                                      rel_tol=1e-10, abs_tol=1e-12)
                              for k in (*ERRORS, 'validation')), 'Raw control changed')
    return new


def summarize(data, indices, meta, controls):
    pairs = [('full', a) for a in ('local', 'global', 'start', 'linear', 'start_at_full',
                                   'global_at_full', 'local_at_full', *FROZEN)]
    pairs.extend(('full_at_'+a, a) for a in ('start', 'global', 'local'))
    if meta['dataset'] == 'Computer':
        pairs.extend([('full', 'undamped'), ('local', 'undamped_local'),
                      ('full', 'undamped_local')])
    if controls:
        pairs.extend(('full', 'old_'+a) for a in LEVELS)
        pairs.extend([('local', 'old_local'), ('global', 'old_global'),
                      ('union_full', 'union_local'), ('union_full', 'union_global')])
    for arm, ref in pairs:
        for metric in ERRORS:
            a, b = ([float(data[s, label][metric]) for s in indices] for label in (arm, ref))
            diff = [x-y for x, y in zip(a, b, strict=True)]
            yield dict(**meta, arm=arm, control=ref, metric=metric, n=len(diff),
                       average=mean(a), sd=stdev(a), reference=mean(b), delta=mean(diff),
                       sd_delta=stdev(diff), wins=sum(v < 0 for v in diff), ties=diff.count(0.),
                       excluded=sum(int(data[s, arm]['undefined']) for s in indices)
                       if metric == 'nmse' else 0)


def simultaneous(data, indices, meta, prefix):
    for metric in ERRORS:
        def beats(s, ref):
            return float(data[s, prefix+'full'][metric]) < float(data[s, ref][metric])
        wins = [s for s in indices if all(beats(s, prefix+k) for k in ('global', 'local'))]
        yield dict(**meta, search=prefix.rstrip('_') or 'fixed', metric=metric,
                   n=len(indices), beats_both=len(wins),
                   also_beats_start=sum(beats(s, 'start') for s in wins) if not prefix else '')


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--previous', action='store_true', help='Include earlier workflow logs')
    args = parser.parse_args()
    stats, wins = [], []
    for name, mapped in [(n, False) for n in NAMES]+[('Computer', True)]:
        data = {}
        for base in batches(name):
            data.update(read_batch(args.root, name, base, mapped, args.previous))
        groups = [(str(b), [b]) for b in batches(name)]
        groups += [('reference', batches(name)[:-2]), ('fresh', NEW), ('all', batches(name))]
        for batch, bases in groups:
            meta = dict(dataset=name, mapped=int(mapped), batch=batch)
            indices = seeds(bases)
            stats.extend(summarize(data, indices, meta, args.previous))
            wins.extend(simultaneous(data, indices, meta, ''))
            if args.previous:
                wins.extend(simultaneous(data, indices, meta, 'union_'))
    suffix = '_previous' if args.previous else ''
    save(args.root/f'paired{suffix}.csv', stats)
    save(args.root/f'simultaneous{suffix}.csv', wins)
    print(f'Checked 300 runs including the map, produced {len(stats)} paired comparisons.')


if __name__ == '__main__':
    main()
