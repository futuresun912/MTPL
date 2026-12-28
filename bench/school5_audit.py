"""Check School trial logs and summarize equal-budget paired test runs."""
import argparse
from pathlib import Path
from statistics import mean, stdev

from mt_compare import validate, check
from tune import save


def comparisons(path, seeds, repeats, extra):
    if repeats < 2 or extra < 0:
        raise ValueError('Use at least two repeats and a nonnegative TPE count')
    all_seeds = [s+i for s in seeds for i in range(repeats)]
    check(len(set(all_seeds)) == len(all_seeds), 'Overlapping split seeds')
    old = validate(path / 'base' / 'School.csv', all_seeds, 8 + extra)
    new = validate(path / 'School.csv', all_seeds, 8 + extra)
    for s in all_seeds:
        check(old[s]['init'] == 'mixed' and new[s]['init'] == 'school', 'Unexpected start')
        check(all(new[s][col] == old[s][col] for col in
                  ('n_train', 'n_val', 'n_test', 'n_refit', 'rank', 'undefined',
                   'optuna_version')), f'Unequal coverage or version at seed {s}')
        check(int(new[s]['undefined']) == 0, f'Missing School NMSE at seed {s}')
    groups = [(str(s), list(range(s, s+repeats))) for s in seeds]
    for batch, ids in groups + [('all', all_seeds)]:
        for metric in ('rmse', 'nmse', 'mae'):
            ref = [float(old[s][metric]) for s in ids]
            full = [float(new[s][metric]) for s in ids]
            diff = [a-b for a, b in zip(full, ref)]
            initial = [float(new[s]['pre_rmse']) for s in ids] if metric == 'rmse' else []
            yield dict(batch=batch, metric=metric, n=len(ids), v4=mean(ref), v5=mean(full),
                       sd=stdev(full), delta=mean(diff), paired_sd=stdev(diff),
                       wins=sum(d < 0 for d in diff), ties=sum(d == 0 for d in diff),
                       pre_rmse=mean(initial) if initial else '',
                       wins_vs_start=sum(a < b for a, b in zip(full, initial)) if initial else '')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('--seeds', type=int, nargs='+', default=[60270, 70270, 100270])
    p.add_argument('--repeats', type=int, default=10)
    p.add_argument('--extra', type=int, default=6)
    args = p.parse_args()
    rows = list(comparisons(args.root, args.seeds, args.repeats, args.extra))
    save(args.root / 'paired.csv', rows)
    print(f"Checked {rows[-1]['n']} School pairs.")
