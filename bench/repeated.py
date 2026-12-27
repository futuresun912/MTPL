"""Reproduce the repeated-holdout experiments. Run from the repository root."""
import os
for var in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[var] = '1'
import argparse
import csv
from pathlib import Path
from time import perf_counter
import numpy as np
from datasets import load
from fast_models import Graph, Params, fit, queries, predict, metrics

SETS = {'MTPL':['SARCOS','School','Computer','Isolet','Parkinsons','Sales'],
        'MMTPL':['SARCOS','Computer','Parkinsons','Housing','WQ','RF1']}


def partition(xs, ys, name, method, seed, limit=None, scaled_pca=True):
    rng = np.random.default_rng(seed)
    shared = name in ('RF1','WQ') or (name=='SARCOS' and method=='MMTPL')
    train_fraction = .6 if method=='MTPL' else .7
    folds = []
    for t, y in enumerate(ys):
        if not shared or t==0:
            perm = rng.permutation(len(y))[:limit]
            n = len(perm)
            idx = np.split(perm,[int(round(train_fraction*n)),int(round((train_fraction+.2)*n))])
        folds.append(idx)
    xparts,yparts = [],[]
    for h in range(3):
        xparts.append([x[f[h]] for x,f in zip(xs,folds)])
        yparts.append([y[f[h]] for y,f in zip(ys,folds)])
    # PCA and all scales are fitted without any validation or test observations.
    if name=='Isolet':
        m = np.vstack(xparts[0])
        mu = m.mean(axis=0)
        u = np.linalg.eigh((m-mu).T@(m-mu))[1][:,-100:]
        xparts = [[(x-mu)@u for x in xx] for xx in xparts]
    a = np.vstack(xparts[0]) if not shared else xparts[0][0]
    mu = a.mean(axis=0)
    scale = a.std(axis=0)
    scale[scale<1e-10] = 1.
    if name=='Isolet' and not scaled_pca:
        scale[:]=np.sqrt(np.mean(scale**2))  # retain the PCA metric
    def transform(x):
        return np.column_stack(((x-mu)/scale,np.ones(len(x))))
    for h in range(3):
        xx = xparts[h]
        xparts[h] = [transform(xx[0])]*len(xx) if shared else list(map(transform,xx))
    if name=='Housing':
        ranges = [(y.min(),np.ptp(y)) for y in yparts[0]]
        yparts = [[(y-lo)/s for y,(lo,s) in zip(yy,ranges)] for yy in yparts]
    return xparts,yparts


def candidates(name,method,large=False):
    # Fields are ridge initializer, pooled fraction, local residual fraction,
    # then MATLAB lambda1, lambda2, lambda3 and MTPL rank.
    if name in ('School','Computer','Sales','Parkinsons'):
        rows = [(4,0,0,1,1,1/16,5),(16,1,.25,4,1,.25,7),
                (64,1,.05,1,.25,1/64,3),(256,1,.25,16,1,.25,5),
                (64,0,.8,4,1/16,1/16,7),(16,.5,.65,1/16,.25,1/64,9)]
    else:
        rows = [(.25,0,.9,.25,1/64,1/256,11),
                (4,0,.5,1,1/16,1/64,7),(16,0,.1,4,.25,.25,5),
                (1/64,0,1,1/16,.25,1/64,9),(64,0,.75,1,.25,.25,3)]
    if large:
        rows = [rows[i] for i in (0,1)]
    return [Params(*r,outer=3 if large else 5,inner=3 if large else 4) for r in rows]


def run(raw,name,method,seed,limit=None,ablate=True):
    xs,ys=partition(*raw,name,method,seed,limit)
    start=perf_counter()
    g=Graph(xs[0],ys[0],method)
    val=queries(g,xs[1])
    small=limit is None and g.n>40000
    configs=candidates(name,method,small)
    setup=perf_counter()-start
    best=np.inf
    trial=[]
    for p in configs:
        start=perf_counter()
        theta,h=fit(g,p,retry=False)
        elapsed=perf_counter()-start
        score=metrics(ys[1],predict(theta,val))['rmse']
        trial.append(score)
        if score<best:
            best=score
            chosen=(p,theta,h,elapsed)
    p,theta,h,elapsed=chosen
    test=queries(g,xs[2])
    result=[]
    for part in (['full','global','local'] if ablate else ['full']):
        if part!='full':
            start=perf_counter()
            theta,h=fit(g,p,part,retry=False)
            elapsed=perf_counter()-start
        err=metrics(ys[2],predict(theta,test))
        result.append(dict(method=method,dataset=name,part=part,seed=seed,cap=limit or 0,
            n_train=g.n,n_val=sum(map(len,ys[1])),n_test=sum(map(len,ys[2])),
            **err,full_validation_rmse=best,validation_grid='|'.join(f'{s:.8g}' for s in trial),
            **vars(p),steps=len(h)-1,initial=h[0],final=h[-1],setup_s=setup,fit_s=elapsed))
    return result


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('method',choices=SETS)
    ap.add_argument('dataset')
    ap.add_argument('--cache',default='.cache')
    ap.add_argument('--repeats',type=int,default=10)
    ap.add_argument('--seed',type=int,default=20270)
    ap.add_argument('--limit',type=int)
    ap.add_argument('--out',default='results/runs')
    ap.add_argument('--no-ablation',action='store_true')
    a=ap.parse_args()
    if a.dataset not in SETS[a.method]:
        ap.error('Dataset missing from the selected paper')
    label='SARCOS_full' if a.dataset=='SARCOS' and a.method=='MMTPL' else a.dataset
    raw=load(label,a.cache)
    path=Path(a.out)/f'{a.method}_{a.dataset}_{a.limit or "all"}.csv'
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',newline='') as f:
        for index in range(a.repeats):
            rows=run(raw,a.dataset,a.method,a.seed+index,a.limit,not a.no_ablation)
            if not index:
                wr=csv.DictWriter(f,fieldnames=rows[0].keys())
                wr.writeheader()
            wr.writerows(rows)
            f.flush()
            print(a.method,a.dataset,index,[(r['part'],round(r['rmse'],4),round(r['fit_s'],3)) for r in rows],flush=True)
