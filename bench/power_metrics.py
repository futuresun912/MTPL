"""Replay validation-selected Table 4 models for additional error metrics."""
from argparse import ArgumentParser
from dataclasses import replace
from pathlib import Path

import numpy as np

from audit_half import read
from audit_tuning import check
from datasets import load
from fast_models import fit, metrics, native_predict, parameters, queries
from half_pair import split
from initializers import tangent_start
from power5_audit import save
from power8 import correct
from power9 import river_start, settings
from power10 import NAMES, SEEDS, SIZES, candidates, direction, refine


def replay(folder, cache, name):
    """Freeze choices from the paired study. Reproduce the saved primary error."""
    target = folder/f'{name}_metrics.csv'
    if target.exists():
        raise FileExistsError(target)
    xs, ys = load('SARCOS_full' if name == 'SARCOS' else name, cache)
    x, y = xs[0], np.column_stack(ys)
    lookup = {}
    for version in ('v9', 'v10'):
        for row in read(folder/f'{name}_{version}.csv'):
            if row['policy'] == 'independent' and row['mode'] in ('path', 'anchor', 'short'):
                key = int(row['seed']), int(row['ntrain']), row['mode'], float(row['p'])
                if key in lookup:
                    raise ValueError('Duplicate model')
                lookup[key] = row
    output = []
    for n in SIZES:
        for seed in SEEDS:
            g, _, _, test, truth, means = split(x, y, name, seed, n)
            q = queries(g, test)
            starts = []
            for kind, p, w, r in settings(name, n):
                pair = (river_start(g, p, kind == 'lag') if name == 'RF1' else
                        correct(g, tangent_start(g, p, w, r)[0]))
                starts.append((p, pair))

            def add(mode, power, theta, expected):
                pred = native_predict(theta, q).reshape(g.T, -1)+means[:, None]
                z = metrics(truth, pred.ravel())
                np.testing.assert_allclose(z['rmse'], float(expected), rtol=1e-10, atol=1e-11)
                output.append(dict(dataset=name, seed=seed, ntrain=n, mode=mode, p=power, **z))

            ref = lookup[seed, n, 'anchor', 1.]
            pair = starts[int(ref['selected_start'])][1]
            add('start', '', parameters(g, *pair), ref['selected_start_rmse'])
            for graph in (g, g.with_power(.5)):
                for mode in ('path', 'short', 'anchor'):
                    row = lookup[seed, n, mode, graph.p]
                    base, pair = starts[int(row['profile'])]
                    p = replace(base, fusion=float(row['fusion']), outer=int(row['outer']))
                    rate = float(row['rate'])
                    if mode == 'path':
                        theta, _ = fit(graph, p, rate=rate, initial_pair=pair,
                                       warm_steps=int(row['warm']), warm_fraction=.25)
                    else:
                        options = ()
                        if mode == 'anchor':
                            options = candidates(g, pair[1], direction(g, *pair, name))
                        theta, _, _, step = refine(graph, p, pair, float(row['initial']), options, rate)
                        if step != float(row['alpha']):
                            raise ArithmeticError('Proposal replay mismatch')
                    add(mode, graph.p, theta, row['test_rmse'])
        print(name, n, 'replayed', flush=True)
    save(target, output)


def audit(folder):
    from statistics import mean
    for name in NAMES:
        rows = read(folder/f'{name}_metrics.csv')
        expected = {}
        for version in ('v9', 'v10'):
            for row in read(folder/f'{name}_{version}.csv'):
                if row['policy'] != 'independent' or row['mode'] == 'direct':
                    continue
                prefix = int(row['seed']), int(row['ntrain'])
                ref = float(row['selected_start_rmse'])
                check(expected.setdefault((*prefix, 'start', ''), ref) == ref, 'Start mismatch')
                expected[(*prefix, row['mode'], row['p'])] = float(row['test_rmse'])
        check(len(rows) == len(expected) == 7*len(SEEDS)*len(SIZES), 'Missing metric rows')
        for r in rows:
            key = int(r['seed']), int(r['ntrain']), r['mode'], r['p']
            check(r['dataset'] == name and key in expected and
                  np.isclose(float(r['rmse']), expected.pop(key), rtol=1e-10, atol=1e-11),
                  'Inconsistent primary score')
            check(int(r['undefined']) == 0 and all(0 <= float(r[k]) < np.inf
                  for k in ('rmse', 'mae', 'nmse')), 'Missing or invalid error metric')
        for mode in ('start', 'path', 'short', 'anchor'):
            group = [r for r in rows if r['mode'] == mode and r['p'] in ('1.0', '')]
            values = [mean(float(r[k]) for r in group) for k in ('rmse', 'nmse', 'mae')]
            print(name, mode, 'mean RMSE, NMSE, MAE', *(round(x, 6) for x in values))


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('name', choices=(*NAMES, 'audit'))
    parser.add_argument('folder', type=Path)
    parser.add_argument('--cache', default='.cache')
    args = parser.parse_args()
    if args.name == 'audit':
        audit(args.folder)
    else:
        replay(args.folder, args.cache, args.name)
