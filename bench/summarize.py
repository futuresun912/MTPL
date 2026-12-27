"""Consolidate per-seed data and check paper comparisons without rounding."""
from pathlib import Path
import argparse
import csv
import math
from statistics import mean,stdev
from collections import defaultdict

ROOT = Path(__file__).resolve().parents[1]/'results'
METRICS = ('rmse','nmse','mae')


def read(name):
    with (ROOT / name).open(newline='') as f:
        return list(csv.DictReader(f))


def write(name, rows):
    with (ROOT / name).open('w',newline='') as f:
        w = csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)


def targets():
    if not all((ROOT / f).exists() for f in ('ijcai_table2.csv','pr_table2.csv')):
        from repeated import SETS
        return {(m,d,k):math.nan for m,names in SETS.items() for d in names for k in METRICS}
    t = {(r['method'],r['dataset'],r['metric'].lower()):float(r['mean'])
         for r in read('ijcai_table2.csv')}
    for r in read('pr_table2.csv'):
        if r['method']=='MMTPL':
            for k in METRICS:
                t['MMTPL',r['dataset'],k] = float(r[k])
    assert len(t)==36
    return t


def collect(src, out):
    rows = [row for f in sorted(Path(src).glob('*.csv')) for row in read(f.resolve())]
    if not rows:
        raise ValueError('Missing repeated holdouts')
    write(out,rows)


def summarize():
    if not (ROOT/'holdouts.csv').exists():
        raise SystemExit('Generate holdouts.csv with python bench/run_holdouts.py first.')
    observed = defaultdict(list)
    for r in read('holdouts.csv'):
        assert float(r['initial'])+1e-7>=float(r['final'])
        assert math.isclose(min(map(float,r['validation_grid'].split('|'))),
                            float(r['full_validation_rmse']),rel_tol=1e-6)
        observed[r['method'],r['dataset'],int(r['cap']),r['part']].append(r)
    truth=targets()
    progress = []
    for (method,dataset,metric),ref in truth.items():
        rows = observed[method,dataset,0,'full']
        assert len(rows)==10 and sorted(int(r['seed']) for r in rows)==list(range(30270,30280))
        data=[float(r[metric]) for r in rows]
        assert all(map(math.isfinite,data))
        missing=sum(int(r['undefined']) for r in rows) if metric=='nmse' else 0
        note = 'partial NMSE' if missing else ('inferred protocol' if dataset=='Housing' else '')
        progress.append(dict(method=method,dataset=dataset,metric=metric,reference=ref,
                        observed=mean(data),sd=stdev(data),gap=mean(data)-ref,
                        omitted_task_splits=missing,note=note,
                        comparison=('no reference' if not math.isfinite(ref) else
                                    'uncertain' if note else ('met' if mean(data)<=ref else 'above'))))
    write('table2_comparison.csv',progress)
    ablations = []
    for (method,dataset,cap,part),rows in sorted(observed.items()):
        if part!='full' or (method,dataset,cap,'local') not in observed:
            continue
        both = {r['seed']:float(r['rmse']) for r in rows}
        out = dict(method=method,dataset=dataset,cap=cap,full=mean(both.values()))
        for alt in ('global','local'):
            other = {r['seed']:float(r['rmse']) for r in observed[method,dataset,cap,alt]}
            assert other.keys()==both.keys() and len(both)==10
            delta = [both[k]-other[k] for k in both]
            out[alt] = mean(other.values())
            out['diff_vs_'+alt] = mean(delta)
            out['wins_vs_'+alt] = sum(d<0 for d in delta)
        ablations.append(out)
    assert len(ablations)==12
    write('ablation.csv',ablations)
    for r in progress:
        print(r['method'],r['dataset'],r['metric'],round(r['observed'],5),r['comparison'])


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--runs')
    ap.add_argument('--pilot')
    a=ap.parse_args()
    if a.runs:
        collect(a.runs,'holdouts.csv')
    if a.pilot:
        collect(a.pilot,'pilot.csv')
    summarize()
