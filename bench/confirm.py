"""Second, preconfigured evaluation with fresh seeds and stronger shrinkage.

The last step is a refit on train+validation for MTPL, as in sarcos_01.
MMTPL uses a 70/20/10 split with no refit. No test-set selection.
"""
from repeated import SETS, partition, load, Graph, Params, fit, queries, metrics
from fast_models import native_predict as predict
import argparse
import csv
from pathlib import Path
from time import perf_counter
import numpy as np


def plans(name):
    # Fit the unpenalized response offset on training data in each task.
    # Ridge start, pooling, local correction, factor, graph, L1, rank.
    options = {
        'School': [(512,1,0,.25,64,1,5),(128,1,0,.25,16,1,7),(1024,1,0,1,256,4,3)],
        'Computer': [(16,1,0,.25,4,.25,5),(32,1,0,.25,16,.25,7),
                     (8,1,0,.25,4,.0625,9),(64,1,0,.25,16,.0625,7)],
        'Parkinsons': [(32,0,0,.25,4,.25,7),(128,0,0,.25,16,1,3),
                       (128,0,.15,.25,1,.25,5),(512,0,0,.25,4,.25,7)],
        'Sales': [(256,1,0,.0625,4,.25,3),(64,1,0,.0625,1,.0625,5)],
        'Isolet': [(256,0,1,.25,.25,.25,7),(4096,0,1,1,1,.25,9),
                   (64,1,1,.25,.0625,.0625,11)],
        'SARCOS': [(.25,0,1,.25,.0625,.015625,11),(4,0,.75,1,.25,.0625,7)],
        'Housing': [(4,1,.5,.25,.015625,.015625,5),(.25,0,.75,1,.015625,.015625,5),
                    (16,1,0,1,1,.015625,5)],
        'WQ': [(16,0,0,.25,1,.0625,5),(64,0,.25,1,.25,.25,5)],
        'RF1': [(.25,0,1,.25,.015625,.00390625,5),(16,0,.75,1,.25,.015625,5)]
    }
    return [Params(*cfg,outer=4,inner=3,smooth=.05) for cfg in options[name]]


def prepare(xs,ys,name,method,refit):
    train = [np.vstack((a,b)) for a,b in zip(xs[0],xs[1])] if refit else xs[0]
    resp = [np.r_[a,b] for a,b in zip(ys[0],ys[1])] if refit else ys[0]
    # Let task-specific intercepts carry the training response means.
    means = [v.mean() for v in resp]
    y = [v-m for v,m in zip(resp,means)]
    g = Graph(train,y,method)
    ev = 2 if refit else 1
    q = queries(g,xs[ev])
    return g,q,np.repeat(means,list(map(len,xs[ev])))


def experiment(raw,name,method,seed,cap,ablation):
    x,y = partition(*raw,name,method,seed,cap,scaled_pca=False)
    g,q,offset = prepare(x,y,name,method,False)
    grid = plans(name)
    scores = []
    for p in grid:
        theta,h = fit(g,p)
        scores.append(metrics(y[1],predict(theta,q)+offset)['rmse'])
    p = grid[int(np.argmin(scores))]
    if method=='MTPL':
        g,q,offset = prepare(x,y,name,method,True)
    else:
        q = queries(g,x[2])
        offset = np.repeat([v.mean() for v in y[0]],list(map(len,x[2])))
    rows = []
    for part in (['full','global','local'] if ablation else ['full']):
        start = perf_counter()
        theta,h = fit(g,p,part)
        fit_time = perf_counter()-start
        m = metrics(y[2],predict(theta,q)+offset)
        rows.append(dict(method=method,dataset=name,part=part,seed=seed,cap=cap or 0,
                    n_train=g.n,n_val=sum(map(len,y[1])),n_test=sum(map(len,y[2])),
                    **m,full_validation_rmse=min(scores),validation_grid='|'.join(f'{s:.8g}' for s in scores),
                    **vars(p),steps=len(h)-1,initial=h[0],final=h[-1],fit_s=fit_time))
    return rows


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('method',choices=SETS)
    parser.add_argument('name')
    parser.add_argument('--cache',default='.cache')
    parser.add_argument('--limit',type=int)
    parser.add_argument('--repeats',type=int,default=10)
    parser.add_argument('--seed',type=int,default=30270)
    parser.add_argument('--out',default='results/confirm')
    parser.add_argument('--no-ablation',action='store_true')
    a=parser.parse_args()
    if a.name not in SETS[a.method]:
        parser.error('Dataset missing from the selected paper')
    label='SARCOS_full' if a.name=='SARCOS' and a.method=='MMTPL' else a.name
    raw=load(label,a.cache)
    path=Path(a.out)/f'{a.method}_{a.name}_{a.limit or "all"}.csv'
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',newline='') as f:
        for i in range(a.repeats):
            rows=experiment(raw,a.name,a.method,a.seed+i,a.limit,not a.no_ablation)
            if not i:
                wr=csv.DictWriter(f,fieldnames=rows[0].keys())
                wr.writeheader()
            wr.writerows(rows)
            f.flush()
            print(a.method,a.name,i,rows[0]['rmse'],flush=True)
