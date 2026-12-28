"""Validate the MMTPL decomposition and scalar-balance experiments."""
import argparse
import csv
from collections import defaultdict
from math import isfinite
from pathlib import Path
from statistics import mean, stdev
from audit_tuning import check, read, study


def verify(rows, trials, seeds, budget, balanced):
    """Require all seed/level cells, finite objectives and first-min selection."""
    keys = (['full', 'local'] if balanced else ['full', 'local', 'global'])
    arms = [(part, str(k)) for part in keys for k in (range(2) if balanced else [0])]
    expected = {(s, *arm) for s in seeds for arm in arms}
    selected, groups = {}, defaultdict(list)

    def key(r):
        return int(r['seed']), r['part'], r.get('scaled', '0')

    for row in rows:
        check(key(row) not in selected, 'Repeated test record')
        selected[key(row)] = row
        check(all(0 <= float(row[k]) < float('inf') for k in ('rmse','nmse','mae')),
              'Nonfinite test error')
    for row in trials:
        groups[key(row)].append(row)
        check(0 <= float(row['final']) <= float(row['initial']) and
              isfinite(float(row['initial'])) and 0 <= float(row['validation']) < float('inf'),
              'Invalid validation metric or objective')
    check(set(selected) == set(groups) == expected, 'Incomplete grid')
    for k, group in groups.items():
        check([int(r['trial']) for r in group] == list(range(budget)), 'Wrong budget')
        winner = min(group, key=lambda r: float(r['validation']))
        check(all(selected[k][field] == v for field, v in winner.items()), 'Wrong winner')
        if balanced and k[-1]=='1':
            for r, control in zip(group, groups[(*k[:2], '0')], strict=True):
                check(float(r['initial']) <= float(control['initial'])*(1+1e-12),
                      'Balancing increased the starting objective')
        if not balanced:
            check(isfinite(float(selected[k]['pre_rmse'])), 'Invalid starting RMSE')
        if k[1]=='global':
            check(all(int(r['local_nnz'])==0 for r in group), 'Local loadings in global fit')
    return selected


def summarize(root, name, base, repeats, extra, balanced, ratios=False):
    stem = name+('_ratios' if ratios else '')+f'_{base}'
    rows, trials = [read(root/(stem+suffix)) for suffix in ('.csv','_trials.csv')]
    check(all(r['dataset']==name and int(r.get('ratios',0))==int(ratios)
              for r in rows+trials), 'Bad dataset')
    seeds = list(range(base, base+repeats))
    found = verify(rows, trials, seeds, 4 if balanced else 8+extra, balanced)
    if not balanced:
        path = root / 'baseline' / f'MMTPL_{name}_MMTPL_{base}.csv'
        list(study(path, repeats))
        old = [r for r in read(path) if r['stage']=='optuna' and r['part']=='full']
        check(len(old)==repeats and len(read(path.with_name(path.stem+'_trials.csv')))
              ==(8+extra)*repeats, 'Unmatched baseline budget')
        for r in old:
            s = int(r['seed'])
            check(r['dataset']==name and r['method']=='MMTPL' and
                  found[s,'full','0']['undefined']==r['undefined'], 'Mismatched rows')
            found[s, 'previous', '0'] = r
    for metric in ('rmse','nmse','mae'):
        for scaled in (['0','1'] if balanced else ['0']):
            def series(part, group=scaled):
                return [float(found[s,part,group][metric]) for s in seeds]
            full = series('full')
            controls = {'local': series('local')}
            if balanced:
                controls['unscaled_full'] = series('full','0')
            else:
                controls.update(previous=series('previous'), global_only=series('global'))
                if metric == 'rmse':
                    controls['start'] = [float(found[s,'full','0']['pre_rmse']) for s in seeds]
            for ref, other in controls.items():
                delta = [a-b for a, b in zip(full, other)]
                yield dict(dataset=name, base=base, n=repeats, scaled=scaled, metric=metric,
                           full=mean(full), sd=stdev(full) if repeats>1 else '',
                           control=ref, reference=mean(other), delta=mean(delta),
                           sd_delta=stdev(delta) if repeats>1 else '',
                           wins=sum(d<0 for d in delta), ties=sum(d==0 for d in delta),
                           excluded=sum(int(found[s,'full',scaled]['undefined']) for s in seeds)
                           if metric=='nmse' else 0)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('root', type=Path)
    ap.add_argument('--balance', action='store_true')
    ap.add_argument('--ratios', action='store_true')
    ap.add_argument('--seeds', type=int, nargs='+')
    ap.add_argument('--repeats', type=int, default=10)
    ap.add_argument('--extra', type=int, default=6)
    args = ap.parse_args()
    bases = args.seeds or ([120270] if args.balance else [60270,70270,100270])
    if (args.repeats<1 or args.extra<0 or (args.balance and args.ratios) or
            len({s+i for s in bases for i in range(args.repeats)})!=len(bases)*args.repeats):
        ap.error('Invalid or overlapping batches')
    names = ['Parkinsons'] if args.ratios else ['Computer','Parkinsons','WQ']
    data = [r for name in names for base in bases for r in summarize(
        args.root, name, base, args.repeats, args.extra, args.balance, args.ratios)]
    output = 'ratios.csv' if args.ratios else 'comparison.csv'
    with (args.root/output).open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=data[0])
        writer.writeheader()
        writer.writerows(data)
    print(f'Checked {len(names)*len(bases)*args.repeats} matched splits.')


if __name__ == '__main__':
    main()
