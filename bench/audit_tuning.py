"""Check tuning logs and rebuild paired test summaries without fitting models."""
import argparse
import csv
from collections import defaultdict
from math import isfinite
from pathlib import Path
from statistics import mean, stdev


def read(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))


def check(condition, message):
    if not condition:
        raise ValueError(message)


def study(path, repeats):
    rows = read(path)
    history = read(path.with_name(path.stem+'_trials.csv'))
    check(rows and history, f'No rows in {path}')
    big = 'trial' in rows[0]
    index = 'trial' if big else 'index'
    first = int(path.stem.removesuffix('_lda').split('_')[-1])
    expected = set(range(first, first+repeats))
    parts = {r.get('part','full') for r in rows}
    keys = {(i,p) for i in expected for p in parts}
    group = lambda r:(int(r['seed']),r.get('part','full'))
    check(keys==set(map(group,rows))==set(map(group,history)),f'Wrong seeds in {path}')
    for r in rows+history:
        check(all(r[k]==rows[0][k] for k in ('method','dataset')),str(path))
        check(0<=float(r['final'])<=float(r['initial'])+1e-7 and
              isfinite(float(r['initial'])) and 0<=float(r['validation'])<float('inf'),
              f'Bad objective or score in {path}')
    for r in rows:
        check(all(0<=float(r[k])<float('inf') for k in ('rmse','nmse','mae')),
              f'Invalid held-out error in {path}')
    counts = set()
    for key in sorted(keys):
        scores = [r for r in history if group(r)==key]
        selected = [r for r in rows if group(r)==key]
        check([int(r[index]) for r in scores]==list(range(len(scores))),f'Trial order at {key}')
        counts.add(len(scores))
        if big:
            blocks = dict(v2=scores[:2],warm=scores[:4],optuna=scores)
            check(len(scores)>4 and [r['warm'] for r in scores[:4]]==['0','0','1','1'],
                  f'Incomplete study at {key}')
        else:
            n = sum(r['source']=='v2' for r in scores)
            sources = ['v2']*n+['schedule']*n+['start']*2
            check(n>0 and [r['source'] for r in scores[:len(sources)]]==sources and
                  all(r['source']=='tpe' for r in scores[len(sources):]),f'Grid order at {key}')
            blocks = dict(v2=scores[:n],schedule=scores[n:2*n],warm=scores[:len(sources)])
            if len(scores)>len(sources):
                blocks['optuna'] = scores
        check(list(blocks)==[r['stage'] for r in selected],f'Incomplete selections at {key}')
        for r in selected:
            best = min(blocks[r['stage']],key=lambda q:float(q['validation']))
            fields = [index,'validation','ridge','share','local','factor','fusion','l1',
                      'rank','outer','inner','smooth','warm']
            if not big:
                fields += ['init','rate','arg','reg','fraction']
            check(all(best[k]==r[k] for k in fields),f'Selection mismatch {path} {key}')
    check(len(counts)==1,f'Inconsistent budget in {path}')
    for part in sorted(parts):
        data = [r for r in rows if r.get('part','full')==part]
        by_stage = defaultdict(dict)
        for r in data:
            by_stage[r['stage']][int(r['seed'])] = r
        for stage,group_rows in by_stage.items():
            for metric in ('rmse','nmse','mae'):
                values = [float(group_rows[i][metric]) for i in sorted(expected)]
                result = dict(study=path.stem,method=rows[0]['method'],dataset=rows[0]['dataset'],
                              part=part,base=first,stage=stage,metric=metric,n=repeats,
                              mean=mean(values),sd=stdev(values) if repeats>1 else '',
                              excluded=sum(int(r['undefined']) for r in group_rows.values())
                              if metric=='nmse' else 0,
                              search_s=mean(float(r['search_s']) for r in group_rows.values()))
                for ref in ['v2','warm']:
                    delta = [v-float(by_stage[ref][i][metric]) for i,v in zip(sorted(expected),values)]
                    result.update({'diff_vs_'+ref:mean(delta),
                                   'sd_vs_'+ref:stdev(delta) if repeats>1 else '',
                                   'wins_vs_'+ref:sum(x<0 for x in delta)})
                yield result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path,nargs='?',default=Path('results/tuning'))
    parser.add_argument('--repeats',type=int,default=10)
    args = parser.parse_args()
    files = sorted(p for p in args.root.rglob('*.csv')
                   if p.name.startswith(('MTPL_','MMTPL_')) and
                   p.with_name(p.stem+'_trials.csv').exists())
    if not files or args.repeats<1:
        parser.error('Expected one or more complete tune.py or tune_large.py studies')
    check(len({p.name for p in files})==len(files),'Duplicate study files')
    result = [r for f in files for r in study(f,args.repeats)]
    with (args.root/'tuning_summary.csv').open('w',newline='') as f:
        w = csv.DictWriter(f,fieldnames=list(result[0]))
        w.writeheader()
        w.writerows(result)
    print(f'Checked {len(files)} studies, summarized {len(result)} rows.')


if __name__=='__main__':
    main()
