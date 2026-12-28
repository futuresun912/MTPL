"""Audit Housing trial and test CSVs, or run offline numeric and isolation checks."""
from argparse import ArgumentParser
from collections import defaultdict
from dataclasses import asdict
from itertools import product
from pathlib import Path
from statistics import mean, stdev

import numpy as np

from audit_tuning import check, read, study
from fast_models import Graph, parameters
from housing import (BASE, REPEATS, DESIGNS, METHODS, PARTS, Coordinates, features, folds,
                     grid, initialize, run)
from repeated import partition
from tune import save

METRICS = ('rmse', 'nmse', 'mae')


def verify(history, tests):
    keys = set(product(range(BASE, BASE+REPEATS), DESIGNS, METHODS, PARTS))
    plans = {m: list(grid(m)) for m in METHODS}
    groups = defaultdict(list)
    scores = {}

    def signature(row):
        key = int(row['seed']), row['design'], row['method'], row['part']
        check(key in keys, 'Wrong Housing split, design or arm')
        check((int(row['n_train']), int(row['n_val'])) == (691, 195), 'Wrong fold sizes')
        check(int(row['features']) == (6 if key[1] in ('raw', 'projected') else 8),
              'Wrong feature count')
        check(0 <= float(row['validation']) < float('inf'), 'Bad validation error')
        return key

    for row in history:
        key = signature(row)
        check(not set(METRICS).intersection(row), 'Held-out error in validation log')
        idx = len(groups[key])
        check(idx == int(row['index']) < 14, 'Bad trial order or budget')
        p, rate, damping = plans[key[2]][idx]
        for name, val in dict(**asdict(p), rate=rate, damping=damping).items():
            check(float(row[name]) == val, 'Wrong candidate')
        if key[-1] == 'start':
            check(row['initial'] == row['final'] == '' and int(row['steps']) == 0,
                  'Fitted start')
        else:
            check(0 <= float(row['final']) <= float(row['initial']) < float('inf')
                  and 0 <= int(row['steps']) <= p.outer, 'Invalid accepted trajectory')
        groups[key].append(row)
    check(set(groups) == keys and all(len(v) == 14 for v in groups.values()), 'Missing trials')
    for row in tests:
        key = signature(row)
        check(key not in scores and int(row['n_test']) == 99 and int(row['undefined']) == 0,
              'Duplicate, incomplete or undefined test record')
        best = min(groups[key], key=lambda q: float(q['validation']))
        check(all(row[k] == best[k] for k in ('index', 'validation')), 'Wrong winner')
        check(all(0 <= float(row[k]) < float('inf') for k in METRICS), 'Bad test errors')
        scores[key] = row
    check(set(scores) == keys, 'Missing test record')
    return scores


def baseline(root, method):
    path = root/'prior'/f'{method}_Housing_MMTPL_{BASE}.csv'
    list(study(path, REPEATS))
    rows = read(path)
    check(all(r['method'] == method and r['protocol'] == 'MMTPL' and r['dataset'] == 'Housing'
              and r['part'] == 'full' and int(r['undefined']) == 0
              and tuple(int(r[k]) for k in ('n_train', 'n_val', 'n_test', 'n_refit'))
              == (691, 195, 99, 691) for r in rows), 'Invalid baseline')
    check(len(read(path.with_name(path.stem+'_trials.csv'))) == 14 * REPEATS,
          'Expected fourteen prior candidates')
    selected = {int(r['seed']): r for r in rows if r['stage'] == 'optuna'}
    check(set(selected) == set(range(BASE, BASE+REPEATS)), 'Missing older TPE selection')
    return selected


def summarize(root):
    scores = verify(read(root/'trials.csv'), read(root/'test.csv'))
    prior = {method: baseline(root, method) for method in METHODS}
    for method, design, metric in product(METHODS, DESIGNS, METRICS):
        data = defaultdict(list)
        for seed in range(BASE, BASE+REPEATS):
            for part in PARTS:
                data[part].append(float(scores[seed, design, method, part][metric]))
            data['raw'].append(float(scores[seed, 'raw', method, 'full'][metric]))
            data['prior'].append(float(prior[method][seed][metric]))
        full = data['full']
        both = [min(a, b) for a, b in zip(data['global'], data['local'])]
        row = dict(method=method, design=design, metric=metric, n=len(full), full=mean(full),
                   sd=stdev(full), beats_both=sum(x < y for x, y in zip(full, both)),
                   also_beats_start=sum(x < min(y, z) for x, y, z in zip(full, both, data['start'])))
        for name in ('global', 'local', 'start', 'raw', 'prior'):
            diff = [x-y for x, y in zip(full, data[name])]
            row[name] = mean(data[name])
            row['delta_'+name] = mean(diff)
            row['wins_'+name] = sum(x < 0 for x in diff)
            row['ties_'+name] = diff.count(0.)
        yield row


def test():
    rng = np.random.default_rng(791)
    xs, ys = [], []
    for n in (25, 27, 32, 31, 28):
        a = rng.normal(size=(n, 6))
        a[::4, 3] = 0
        a[::7, 1:3] = 0
        xs.append(a)
        ys.append(a[:, 4] + .25 * rng.normal(size=n))
    x, y = folds((xs, ys), 97)
    reference, response = partition(xs, ys, 'Housing', 'MMTPL', 97)
    transform = Coordinates(x[0], y[0], 'spatial')
    for j in range(3):
        for a, b, c, d in zip(x[j], reference[j], y[j], response[j]):
            np.testing.assert_allclose(features(a, 'raw'), b, rtol=0, atol=1e-14)
            np.testing.assert_array_equal(c, d)
    changed = [1 - y[0][0]] + y[0][1:]
    other = Coordinates(x[0], changed, 'spatial')
    for xx in x:
        np.testing.assert_array_equal(transform.transform(xx)[0], other.transform(xx)[0])
    design = [features(t, 'projected') for t in x[0]]
    prior = np.column_stack([np.vstack(x[0])[:, 0], np.vstack(transform.transform(x[0]))])
    initial = []
    for method in METHODS:
        g = Graph(design, y[0], method)
        p = list(grid(method))[3][0]
        initial.append(parameters(g, *initialize(g, p, prior)))
    np.testing.assert_allclose(*initial, atol=1e-12)
    trace, result = run(x, y, 97)
    x2 = [*x[:2], [np.full_like(a, np.nan) for a in x[2]]]
    y2 = [*y[:2], [a + 10. for a in y[2]]]
    check(run(x2, y2, 97, True) == (trace, []), 'Test features reached validation')
    trace2, result2 = run(x, y2, 97)
    check(trace == trace2 and all(r['index'] == s['index'] and r['rmse'] != s['rmse']
                                   for r, s in zip(result, result2, strict=True)),
          'Test labels affected selection')
    print('Housing transforms, day exclusion, factor initialization and test isolation passed.')


if __name__ == '__main__':
    ap = ArgumentParser(description=__doc__)
    ap.add_argument('--audit', type=Path, help='Validate the complete 30-split study')
    args = ap.parse_args()
    if args.audit is None:
        test()
    else:
        out = list(summarize(args.audit))
        save(args.audit/'summary.csv', out)
        print(f'Checked {REPEATS} Housing splits and {len(out)} aggregate rows.')
