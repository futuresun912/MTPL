"""Reproduce and audit the two ten-split studies.

Use --part audit to rebuild summaries without fitting any models. The two
preconfigured seed ranges intentionally stay separate in the output.
"""
import argparse
import csv
import math
from pathlib import Path
from statistics import mean, stdev
import subprocess
import sys

from repeated import SETS

HERE = Path(__file__).resolve().parent
BASES = (30270, 60270)
BIG = ('SARCOS','RF1')
METRICS = ('rmse','nmse','mae')


def launch(name,*args):
    subprocess.run([sys.executable, str(HERE/name), *map(str,args)],check=True)


def produce(root, part, cache, octave):
    if part in ('all','small'):
        for method, datasets in SETS.items():
            for data in datasets:
                flags = ['--metric'] if data=='Isolet' else []
                launch('refine.py',method,data,'--cache',cache,'--out',root/'refined',*flags)
        launch('refine.py','MTPL','Isolet','--full-only','--cache',cache,'--out',root/'refined')
        for data in SETS['MMTPL']:
            launch('refine.py','MTPL',data,'--pr','--full-only','--cache',cache,'--out',root/'refined')
    if part in ('all','large'):
        for seed in BASES:
            for data in BIG:
                flag = '--overlap' if data=='SARCOS' else '--robust'
                launch('large.py',data,'--tree',flag,'--seed',seed,'--cache',cache,
                       '--out',root/'large'/str(seed))
    if part in ('all','matlab'):
        launch('mtpl_repeat.py','--out',root/'mtpl_repeat.csv','--octave',octave)


def write(path,rows):
    with path.open('w',newline='') as f:
        out=csv.DictWriter(f,fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)


def load_rows(path,parts=('full',),ranges=BASES):
    """Reject accidental seed reuse, partial runs and selection mismatches."""
    rows={}
    with path.open(newline='') as f:
        for row in csv.DictReader(f):
            key=int(row['seed']),row.get('part','full')
            if key in rows:
                raise ValueError(f'Duplicate {key} in {path}')
            for k in METRICS:
                val=float(row[k])
                if val<0 or not math.isfinite(val):
                    raise ValueError(f'Invalid {k} for {key} in {path}')
            if 'window' in row:
                ok = int(row['window'])==(96 if float(row['val96'])<=float(row['val192']) else 192)
                initial,final = float(row['initial_obj']),float(row['final_obj'])
            else:
                initial,final = float(row['initial']),float(row['final'])
                if 'grid' in row:
                    grid = list(map(float,row['grid'].split('|')))
                    ok = float(row['validation'])==min(grid)==grid[int(row['trial'])]
                else:
                    best = min(map(float,row['validation_grid'].split('|')))
                    ok = math.isclose(float(row['full_validation_rmse']),best,rel_tol=1e-6)
            if not (ok and math.isfinite(initial) and math.isfinite(final) and 0<=final<=initial+1e-7):
                raise ValueError(f'Objective or validation mismatch for {key} in {path}')
            rows[key]=row
    expected={(seed,part) for b in ranges for seed in range(b,b+10) for part in parts}
    if rows.keys()!=expected:
        raise ValueError(f'Incomplete or unexpected data in {path}: {rows.keys() ^ expected}')
    return rows


def values(rows,base,part='full',metric='rmse'):
    return [float(rows[i,part][metric]) for i in range(base,base+10)]


def comparison(label,a,b):
    delta=[x-y for x,y in zip(a,b,strict=True)]
    return {label:mean(b),'diff_vs_'+label:mean(delta),'sd_diff_vs_'+label:stdev(delta),
            'wins_vs_'+label:sum(d<0 for d in delta)}


def audit(root):
    summary,ablation,paired=[],[],[]
    for method,datasets in SETS.items():
        for dataset in datasets:
            f = root/'refined'/f'{method}_{dataset}_{method}.csv'
            iso = dataset=='Isolet'
            variants=load_rows(f.with_name(f.stem+'_lda.csv') if iso else f,
                               parts=('full','global','local'))
            if iso:
                primary=load_rows(f)
            elif method=='MTPL' and dataset=='SARCOS':
                primary=load_rows(root/'mtpl_repeat.csv')
            else:
                primary=variants
            if method=='MMTPL':
                other=load_rows(root/'refined'/f'MTPL_{dataset}_MMTPL.csv')
            for b in BASES:
                info=dict(base=b,method=method,dataset=dataset)
                if method=='MMTPL' and dataset in BIG:
                    primary=load_rows(root/'large'/str(b)/f'MMTPL_{dataset}_all.csv',ranges=[b])
                for metric in METRICS:
                    errors=values(primary,b,metric=metric)
                    missing=sum(int(primary[i,'full'].get('undefined',0)) for i in range(b,b+10))
                    summary.append(dict(**info,metric=metric,mean=mean(errors),sd=stdev(errors),
                        excluded=missing if metric=='nmse' else 0,
                        inferred_protocol=int(dataset=='Housing')))
                extra=dict(cap=int(variants[b,'full']['cap']),metric_transform=int(iso))
                a=values(variants,b)
                ablation.append(dict(**info,**extra,full=mean(a),
                    **comparison('global',a,values(variants,b,'global')),
                    **comparison('local',a,values(variants,b,'local')),
                    **comparison('initial',a,values(variants,b,metric='pre_rmse'))))
                if method=='MMTPL':
                    for i in range(b,b+10):
                        for field in ('n_train','n_val','n_test','cap','protocol'):
                            if variants[i,'full'][field]!=other[i,'full'][field]:
                                raise ValueError(f'Inconsistent {field} for paired study {dataset}')
                    for metric in METRICS:
                        a=values(variants,b,metric=metric)
                        paired.append(dict(base=b,dataset=dataset,metric=metric,cap=extra['cap'],
                            MMTPL=mean(a),**comparison('MTPL',a,values(other,b,metric=metric))))
    for file,rows in [('summary',summary),('ablations',ablation),('paired',paired)]:
        write(root/(file+'.csv'),rows)
        print(file,len(rows),'rows')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache',default='.cache')
    parser.add_argument('--octave',default='octave-cli')
    parser.add_argument('--out',type=Path,default=Path('results/refinement'))
    parser.add_argument('--part',choices=['small','large','matlab','all','audit'],default='all')
    args=parser.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    produce(args.out,args.part,args.cache,args.octave)
    if args.part in ('all','audit'):
        audit(args.out)


if __name__=='__main__':
    main()
