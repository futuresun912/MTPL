"""Compare two and four inner calibration fits at the same outer grid budget."""
from argparse import ArgumentParser
from pathlib import Path
from statistics import mean, median, stdev
from time import process_time_ns

import numpy as np

from audit_controlled import files
from audit_tuning import check, read
from ratings12 import METHODS
from repeated import load
from tune import save
from tune12 import run, select

SEEDS = range(1400270, 1400290)
FOLDS = (4, 2)
SCORES = ('validation', 'rmse', 'nmse', 'mae')


def benchmark(raw, method, dest):
    stem = 'budget_'+method
    paths = [dest/(stem+s) for s in ('.csv', '_trials.csv')]
    if any(p.exists() for p in paths):
        raise FileExistsError('Choose a fresh output folder')
    rows, trace = [], []
    for i, seed in enumerate(range(SEEDS.start-1, SEEDS.stop)):
        for order, folds in enumerate(FOLDS if i % 2 else FOLDS[::-1]):
            start = process_time_ns()
            tests, trials = run(raw, method, seed, ('grid',), folds=folds)
            elapsed = process_time_ns()-start
            if i:
                row, = tests
                rows.append(dict(**row, folds=folds, order=order, ns=elapsed))
                trace.extend(dict(**x, folds=folds) for x in trials)
        print(method, seed, flush=True)
    # Write with a common schema, including the default four-fold label.
    for path, records in zip(paths, (rows, trace), strict=True):
        for r in records:
            r.setdefault('variant', 'four_folds')
        save(path, records)


def summarize(method, tests, trace):
    pairs = {}
    counts = (3040, 760) if method == 'MTPL' else (2660, 380)
    check(len(tests) == 2*len(SEEDS) and len(trace) == 14*len(tests), 'Incomplete budget log')
    for i, r in enumerate(tests):
        seed = SEEDS[i//2]
        folds = FOLDS[(i//2+i%2) % 2]
        label = 'two_folds' if folds == 2 else 'four_folds'
        trial = trace[14*i:14*(i+1)]
        values = iter(float(x['validation']) for x in trial)
        winner, replay = select(method, seed, lambda p: (None, next(values)), ('grid',))
        for expected, saved in zip(replay, trial, strict=True):
            data = dict(**expected, folds=folds, variant=label)
            check({k: str(v) for k, v in data.items()} == saved, 'Grid changed')
        correct = dict(winner['grid'][0], order=i%2, folds=folds, variant=label)
        check(all(r[k] == str(v) for k, v in correct.items()), 'Wrong validation winner')
        check((int(r['n_fit']), int(r['n_test'])) == counts and int(r['ns']) > 0,
              'Split size or timing')
        check(all(0 <= float(r[k]) < np.inf for k in SCORES) and
              float(r['mae']) <= float(r['rmse'])+1e-12, 'Invalid error')
        pairs[seed, folds] = r
    for seed in SEEDS:
        a, b = [int(pairs[seed, k]['undefined']) for k in FOLDS]
        check(0 <= a == b < 190, 'Undefined tasks differ')
    for key in (*SCORES, 'seconds'):
        time = key == 'seconds'

        def score(s, k):
            r = pairs[s, k]
            return int(r['ns'])/1e9 if time else float(r[key])

        four, two = [[score(s, k) for s in SEEDS] for k in FOLDS]
        stat = median if time else mean
        diff = [b-a for a, b in zip(four, two, strict=True)]
        yield dict(method=method, metric=key, n=len(two), four=stat(four), two=stat(two),
                   delta=stat(two)-stat(four), paired_sd=stdev(diff),
                   wins=sum(d < 0 for d in diff), ties=diff.count(0),
                   undefined=sum(int(pairs[s, 4]['undefined']) for s in SEEDS))


def audit(dest):
    result = [r for m in METHODS for r in summarize(m, *files(dest, 'budget_'+m))]
    path = dest/'budget_summary.csv'
    if path.exists():
        check(read(path) == [{k: str(v) for k, v in r.items()} for r in result],
              'Budget summary mismatch')
    else:
        save(path, result)
    print('Verified Computer grids, selected trials and paired budgets.')


if __name__ == '__main__':
    ap = ArgumentParser(description=__doc__)
    ap.add_argument('--out', type=Path, default=Path('results/ratings13'))
    ap.add_argument('--cache', default='.cache')
    option = ap.add_mutually_exclusive_group(required=True)
    option.add_argument('--method', choices=METHODS)
    option.add_argument('--audit', action='store_true')
    args = ap.parse_args()
    if args.audit:
        audit(args.out)
    else:
        args.out.mkdir(exist_ok=True, parents=True)
        benchmark(load('Computer', args.cache), args.method, args.out)
