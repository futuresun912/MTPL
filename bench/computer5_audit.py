"""Rebuild paired Computer comparisons from the validation and outcome logs."""
from argparse import ArgumentParser
from pathlib import Path
from statistics import mean, stdev

from audit_levels import verify
from audit_tuning import check, read
from tune import save


def batch(root, base, repeats, refit=False):
    seeds = range(base, base+repeats)
    outputs, logged = {}, {}
    for version in ('v4', 'v5'):
        rows, trials = [read(root/version/f'Computer_{base}{suffix}.csv')
                        for suffix in ('', '_trials')]
        check(all(r['dataset']=='Computer' for r in rows+trials), 'Unexpected dataset')
        outputs[version] = verify(rows, trials, seeds, 14, False)
        fields = ('strength', 'noise', 'residual', 'factor', 'fusion', 'l1', 'rate', 'smooth')
        logged[version] = {(r['seed'], r['part'], r['trial']): tuple(float(r[k]) for k in fields)
                           for r in trials if int(r['trial'])<8}
        if version == 'v5':
            check(all(0 < float(r['scale']) < float('inf') and
                      float(r['spread_pool']) == float(r['strength'])+.25 for r in trials),
                  'Bad balance or pooling setting')
    check(logged['v4']==logged['v5'], 'Mismatched fixed search profiles')
    if refit:
        refitted = read(root/'refit'/f'Computer_{base}.csv')
        outputs['refit'] = {}
        for row in refitted:
            key = int(row['seed']), row['part'], '0'
            check(key in outputs['v5'] and key not in outputs['refit'],
                  'Unexpected refit seed or duplicate')
            winner = outputs['v5'][key]
            check(all(float(row[k])==float(winner[k]) for k in fields+('trial', 'validation')),
                  'Refit did not replay selected configuration')
            check(row['dataset']=='Computer' and int(row['n_train'])==190*18 and
                  0 <= float(row['final']) <= float(row['initial']) < float('inf') and
                  all(0 <= float(row[p+m]) < float('inf') for p in ('', 'pre_')
                      for m in ('rmse', 'mae', 'nmse')), 'Invalid refit')
            check(key[1]!='global' or int(row['local_nnz'])==0, 'Invalid global-only refit')
            outputs['refit'][key] = row
        check(outputs['refit'].keys()==outputs['v5'].keys(), 'Incomplete refit')
    result = {}
    for s in seeds:
        data = {f'{v}_{level}': outputs[v][s, level, '0']
                for v in outputs for level in ('full', 'global', 'local')}
        check(len({row['undefined'] for row in data.values()})==1,
              'Mismatched NMSE denominators')
        result[s] = data
    return result


def summarize(data, label):
    version, control = ('refit', 'v5') if 'refit_full' in next(iter(data.values())) else ('v5', 'v4')
    for metric in ('rmse', 'mae', 'nmse'):
        def series(key, m=metric):
            return [float(data[s][key][m]) for s in sorted(data)]
        full = series(version+'_full')
        references = {k: series(k) for k in (control+'_full', version+'_local', version+'_global')}
        references[version+'_start'] = series(version+'_full', 'pre_'+metric)
        for ref, other in references.items():
            delta = [a-b for a, b in zip(full, other, strict=True)]
            yield dict(base=label, n=len(data), metric=metric, full=mean(full),
                       sd=stdev(full) if len(data)>1 else '', control=ref,
                       reference=mean(other), delta=mean(delta),
                       sd_delta=stdev(delta) if len(data)>1 else '',
                       wins=sum(x < 0 for x in delta), ties=sum(x == 0 for x in delta),
                       excluded=sum(int(r[version+'_full']['undefined']) for r in data.values())
                       if metric=='nmse' else 0)


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('--seeds', type=int, nargs='+', default=[60270, 70270, 100270, 150270])
    p.add_argument('--repeats', type=int, default=10)
    p.add_argument('--refit', action='store_true')
    args = p.parse_args()
    if args.repeats < 1 or min(args.seeds)<0:
        p.error('Invalid seed range')
    pooled, rows = {}, []
    for base in args.seeds:
        data = batch(args.root, base, args.repeats, args.refit)
        check(not pooled.keys() & data.keys(), 'Overlapping seed ranges')
        pooled.update(data)
        rows.extend(summarize(data, base))
    if args.seeds == [60270, 70270, 100270, 150270] and args.repeats == 10:
        rows.extend(summarize({k: v for k, v in pooled.items() if k < 150270}, 'reference'))
    rows.extend(summarize(pooled, 'all'))
    save(args.root/('refit_comparison.csv' if args.refit else 'comparison.csv'), rows)
    print(f'Checked {len(pooled)} paired Computer splits.')


if __name__ == '__main__':
    main()
