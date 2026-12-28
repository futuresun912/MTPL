"""Audit MTPL trials and summarize matched v3 and partially pooled studies."""
from audit_tuning import check, read, study
from collections import defaultdict
from math import isfinite
from pathlib import Path
from statistics import mean, stdev
import argparse
import csv


def validate(path, seeds, budget):
    """Verify trial coverage, objective descent and exact winner transfer."""
    rows = read(path)
    history = read(path.with_name(path.stem + '_trials.csv'))
    logs = defaultdict(list)
    final = {int(r['seed']): r for r in rows}
    for r in history:
        logs[int(r['seed'])].append(r)
    check(set(final) == set(logs) == set(seeds) and len(rows) == len(seeds),
          f'Unexpected or repeated seeds in {path}')
    for r in history + rows:
        check(r['method'] == 'MTPL' and r['dataset'] == path.stem,
              f'Wrong method or dataset in {path}')
        check(all(0 <= float(r[k]) < float('inf') for k in ('validation', 'rmse', 'mae', 'nmse')),
              f'Nonfinite metric in {path}')
        check(0 <= float(r['final']) <= float(r['warm_objective']) <= float(r['initial'])
              and isfinite(float(r['initial'])), f'Invalid objective in {path}')
    for seed, r in final.items():
        trace = logs[seed]
        check([int(v['index']) for v in trace] == list(range(budget))
              and [v['source'] for v in trace] == ['fixed']*8 + ['tpe']*(budget-8),
              f'Wrong budget or order for seed {seed}')
        best = min(trace, key=lambda v: float(v['validation']))
        fields = ('index', 'validation', 'init', 'arg', 'reg', 'rate', 'ridge', 'share',
                  'local', 'factor', 'fusion', 'l1', 'rank', 'outer', 'inner', 'smooth',
                  'warm', 'fraction', 'n_train', 'n_val')
        check(all(best[k] == r[k] for k in fields), f'Wrong selection for seed {seed}')
    return final


def paired(root, name, bases, repeats, extra):
    seeds = [base+i for base in bases for i in range(repeats)]
    check(repeats > 0 and extra > 0 and len(set(seeds)) == len(seeds), 'Invalid paired design')
    final = validate(root / (name + '.csv'), seeds, 8 + extra)
    for base in bases:
        path = root / 'baseline' / f'MTPL_{name}_MTPL_{base}.csv'
        list(study(path, repeats))
        history = read(path.with_name(path.stem + '_trials.csv'))
        check(len(history) == (8+extra)*repeats, f'Baseline budget differs in {path}')
        old = {int(r['seed']): r for r in read(path) if r['stage'] == 'optuna'}
        batch = list(range(base, base+repeats))
        for seed in batch:
            check(all(old[seed][k] == final[seed][k] for k in
                      ('dataset', 'method', 'n_train', 'n_val', 'n_refit', 'n_test', 'undefined')),
                  f'Unequal coverage for {seed}')
        for key in ('rmse', 'nmse', 'mae'):
            v3 = [float(old[i][key]) for i in batch]
            v4 = [float(final[i][key]) for i in batch]
            diff = [y-x for x, y in zip(v3, v4)]
            init = [float(final[i]['pre_rmse']) for i in batch]
            yield dict(dataset=name, base=base, metric=key, n=repeats,
                       v3=mean(v3), v4=mean(v4), sd=stdev(v4) if repeats > 1 else '',
                       delta=mean(diff), sd_delta=stdev(diff) if repeats > 1 else '',
                       wins=sum(x < 0 for x in diff),
                       excluded=sum(int(final[i]['undefined']) for i in batch) if key == 'nmse' else 0,
                       pre_rmse=mean(init) if key == 'rmse' else '',
                       wins_vs_start=sum(x < y for x, y in zip(v4, init)) if key == 'rmse' else '')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('root', type=Path, nargs='?', default=Path('results/mt_search'))
    ap.add_argument('--datasets', nargs='+', default=['School', 'Sales', 'Parkinsons', 'Computer'])
    ap.add_argument('--seeds', type=int, nargs='+', default=[60270, 70270, 100270])
    ap.add_argument('--repeats', type=int, default=10)
    ap.add_argument('--extra', type=int, default=6)
    args = ap.parse_args()
    pairs = [row for name in args.datasets
             for row in paired(args.root, name, args.seeds, args.repeats, args.extra)]
    output = args.root / 'paired.csv'
    with output.open('w', newline='') as f:
        wr = csv.DictWriter(f, fieldnames=list(pairs[0]))
        wr.writeheader()
        wr.writerows(pairs)
    print(f'Wrote {len(pairs)} paired comparisons to {output}')


if __name__ == '__main__':
    main()
