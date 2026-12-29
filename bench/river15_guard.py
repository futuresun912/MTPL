"""Separate RF1 stability check after the v15 midpoint experiment."""
from argparse import ArgumentParser
from itertools import product
from pathlib import Path
import numpy as np

from river15 import (KEYS, POWERS, check, data, read, run, save, strings, validate)

SEEDS = range(1570270, 1570280)
STRESS = 1560278
MODES = ('v14', 'anchored', 'guarded')
SIZES = ('300', '500')


def compare(x, y, size, seed):
    logs, scores = [], []
    for mode in MODES:
        trace, result, _ = run(x, y, size, seed, mode)
        logs.extend(dict(mode=mode, protected='', assignment='', prior_scores='',
                         stage='', energy='', norm='', weak='', strong='') | r for r in trace)
        scores.extend(dict(mode=mode, **r) for r in result)
    return logs, scores


def paths(folder, size, seed):
    return [folder/f'{size}_{seed}_{tag}.csv' for tag in ('trials', 'tests')]


def experiment(folder, cache, size):
    folder.mkdir(exist_ok=True, parents=True)
    x, y = data('RF1', cache)
    for seed in (STRESS, *SEEDS):
        files = paths(folder, size, seed)
        if any(f.exists() for f in files):
            raise FileExistsError('Use a new directory')
        for dest, rows in zip(files, compare(x, y, size, seed)):
            save(dest, rows)
        print(size, seed, flush=True)


def audit(folder, cache, replay=False):
    if replay:
        x, y = data('RF1', cache)
    out = []
    for size in SIZES:
        scores = {}
        for seed in (STRESS, *SEEDS):
            trace, tests = map(read, paths(folder, size, seed))
            check(len(trace) == 6 and len(tests) == 8 and
                  all(r['batch'] == size and int(r['seed']) == seed for r in trace+tests),
                  'Guard coverage')
            for mode in MODES:
                log = [r for r in trace if r['mode'] == mode]
                rows = [r for r in tests if r['mode'] == mode]
                validate(log, rows, mode)
                for r in rows:
                    if r['arm'] != 'warm':
                        scores[seed, mode, float(r['p'])] = r
            for field in ('assignment', 'prior_scores'):
                check(trace[2][field] == trace[4][field], 'Different starting decisions')
            if replay and seed in (STRESS, SEEDS[0]):
                a, b = compare(x, y, size, seed)
                check(strings(a) == trace and strings(b) == tests, 'Guard replay mismatch')
        for label, seeds in [('fresh', SEEDS), ('stress', [STRESS])]:
            for p, k in product(POWERS, KEYS):
                old, mid, new = [np.array([float(scores[s, m, p][k]) for s in seeds]) for m in MODES]
                out.append(dict(batch=size, sample=label, n=len(seeds), p=p, metric=k,
                                v14=old.mean(), midpoint=mid.mean(), guarded=new.mean(),
                                wins=int((new < old).sum()), vs_mid=int((new < mid).sum())))
    dest = folder/'summary.csv'
    if dest.exists():
        check(strings(out) == read(dest), 'Guard summary mismatch')
    else:
        save(dest, out)
    print('RF1 guard logs verified. Stress and fresh results are separate.')


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    task = parser.add_mutually_exclusive_group(required=True)
    task.add_argument('--run', choices=SIZES)
    task.add_argument('--replay', action='store_true')
    task.add_argument('--audit', action='store_true')
    parser.add_argument('--out', type=Path, default=Path('results/river15/guard'))
    parser.add_argument('--cache', default='.cache')
    args = parser.parse_args()
    if args.run:
        experiment(args.out, args.cache, args.run)
    else:
        audit(args.out, args.cache, args.replay)
