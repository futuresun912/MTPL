"""Matched and fresh holdouts with separate validation for each ablation.

Run from the project root. For the two largest PR datasets this script
only covers the 2,000-row paired study. Run large.py for full-size results.
"""
from repeated import partition, SETS, load
from fast_models import Graph, Params, fit, start, queries, metrics, parameters
from fast_models import native_predict as predict
from initializers import posterior, speech_metric, tangent_start, TangentDistances
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
import argparse
import csv
import numpy as np


@dataclass(frozen=True)
class Trial:
    init: str
    param: Params
    rate: float
    arg: float = 0.
    reg: float = 0.


def trials(name):
    if name in ('Computer','School','Sales','Parkinsons'):
        p = Params(1,0,.02,1/64,16,1/16,11,2,2,.01)
        q = Params(1,0,.10,1/16,4,1/64,7,3,2,.02)
        return [Trial('eb',p,.12,np.inf), Trial('eb',p,.12,8.),
                Trial('eb',q,.65,8.)]
    if name == 'SARCOS':
        p = Params(.5,0,1,1/64,1/16,1/64,11,3,2,.01)
        return [Trial('tangent',p,.35,1.,.03),Trial('tangent',p,.35,3.,.01),
                Trial('tangent',p,.60,1.,.003)]
    if name == 'Isolet':
        return [Trial('ridge',Params(v,0,frac,.25,.0625,.015625,11,4,3,.05),.8)
                for v,frac in [(256,1.),(2048,.9),(8192,.75)]]
    if name == 'RF1':
        return [Trial('ridge',Params(r,0,f,1,.25,.015625,7,3,2,.05),.75)
                for r,f in [(1.,1.),(16.,.75)]]
    if name == 'Housing':
        return [Trial('ridge',Params(r,1,f,.25,.015625,.015625,7,3,2,.01),.6)
                for r,f in [(4.,.5),(.25,.85),(16.,0.)]]
    if name == 'WQ':
        return [Trial('ridge',Params(r,0,f,.25,1,.0625,7,3,2,.01),.75)
                for r,f in [(16.,.05),(128.,.25),(512.,.5)]]
    raise ValueError(name)


class Fold:
    """Training-only graph and initializer cache. No query targets."""
    def __init__(self,x,y,z,name,method,metric,*,distance_bytes=32*1024**2):
        if name=='Isolet' and metric:
            m = speech_metric(x,y)
            def transform(a):
                return [np.column_stack([v[:,:-1]@m,v[:,-1]]) for v in a]
            x,z = transform(x),transform(z)
        if name=='RF1':
            a = x[0]
            lo,hi = np.quantile(a,[.002,.998],axis=0)
            clip = np.clip(a,lo,hi)
            mu,s = clip.mean(axis=0),clip.std(axis=0)
            mu[-1] = 0
            s[s<1e-10] = 1
            x = [(clip-mu)/s]*len(x)
            z = [(np.clip(z[0],lo,hi)-mu)/s]*len(z)
        self.means = np.array([v.mean() for v in y])
        self.g = Graph(x,[v-m for m,v in zip(self.means,y)],method)
        self.query = queries(self.g,z)
        self.offset = np.repeat(self.means,list(map(len,z)))
        self.response,self.z,self.cache = y,z,{}
        self._tangent = TangentDistances(distance_bytes)

    def initialize(self, trial):
        g = self.g
        if trial.init=='tangent':
            return tangent_start(g,trial.param,trial.arg,trial.reg,distances=self._tangent)
        if trial.init=='eb':
            if trial.arg not in self.cache:
                w = posterior(g.xs,self.response,32,trial.arg)
                w[:,-1] -= self.means
                self.cache[trial.arg] = w
            w = self.cache[trial.arg]
            return start(g,trial.param,w),lambda z: np.concatenate([v@b for v,b in zip(z,w)])
        return start(g,trial.param),None

    def run(self,trial,part,pair):
        theta,h = fit(self.g,trial.param,part,initial_pair=pair,rate=trial.rate)
        pred = predict(theta,self.query)+self.offset
        return (pred,h)


def one(raw,method,name,protocol,seed,ablate=True,metric=False,validation_only=False):
    if name not in SETS[protocol]:
        raise ValueError('Unknown protocol/dataset combination')
    cap = 2000 if protocol=='MMTPL' and name in ('SARCOS','RF1') else None
    xs,ys = partition(*raw,name,protocol,seed,cap,scaled_pca=False)
    parts = ['full','global','local'] if ablate else ['full']
    grid = trials(name)
    start_time = perf_counter()
    train = Fold(xs[0],ys[0],xs[1],name,method,metric)
    scores = {part:[] for part in parts}
    for trial in grid:
        pair,_ = train.initialize(trial)
        for part in parts:
            pred,_ = train.run(trial,part,pair)
            scores[part].append(metrics(ys[1],pred)['rmse'])
    if validation_only:
        return scores
    chosen = {part:int(np.argmin(scores[part])) for part in parts}
    select_s = perf_counter()-start_time
    if protocol=='MTPL':
        x = [np.vstack(u) for u in zip(xs[0],xs[1])]
        y = [np.concatenate(u) for u in zip(ys[0],ys[1])]
    else:
        x,y = xs[0],ys[0]
    final = Fold(x,y,xs[2],name,method,metric)
    out = []
    for idx in sorted(set(chosen.values())):
        trial = grid[idx]
        tic = perf_counter()
        pair,base = final.initialize(trial)
        init_s = perf_counter()-tic
        for part in parts:
            if chosen[part]!=idx:
                continue
            tic = perf_counter()
            pred,h = final.run(trial,part,pair)
            fit_predict_s = perf_counter()-tic
            a,b = pair
            if part=='global':
                b = b.copy()
                b[final.g.T:] = 0.
            warm = predict(parameters(final.g,a,b),final.query)+final.offset
            pre = metrics(ys[2],warm)['rmse']
            control = (metrics(ys[2],base(final.z)+final.offset)['rmse']
                       if base is not None else np.nan)
            out.append(dict(method=method,dataset=name,protocol=protocol,part=part,
                seed=seed,cap=cap or 0,metric=int(metric),n_train=final.g.n,
                n_val=sum(map(len,ys[1])),n_test=sum(map(len,ys[2])),
                **metrics(ys[2],pred),trial=idx,validation=scores[part][idx],
                grid='|'.join(map(str,scores[part])),init=trial.init,rate=trial.rate,
                arg=trial.arg,reg=trial.reg,**vars(trial.param),steps=len(h)-1,
                initial=h[0],final=h[-1],pre_rmse=pre,control_rmse=control,
                select_s=select_s,init_s=init_s,fit_predict_s=fit_predict_s))
    return out


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('method',choices=SETS)
    parser.add_argument('dataset')
    parser.add_argument('--pr',action='store_true',help='Use the 70/20/10 protocol for MTPL')
    parser.add_argument('--metric',action='store_true',help='Train-only LDA metric for Isolet')
    parser.add_argument('--full-only',action='store_true')
    parser.add_argument('--validation-only',action='store_true')
    parser.add_argument('--seeds',type=int,nargs='+',default=[30270,60270])
    parser.add_argument('--repeats',type=int,default=10)
    parser.add_argument('--cache',default='.cache')
    parser.add_argument('--out',type=Path,default=Path('results/refined'))
    a=parser.parse_args()
    protocol='MMTPL' if a.pr else a.method
    seeds=[b+i for b in a.seeds for i in range(a.repeats)]
    if (not seeds or len(set(seeds))!=len(seeds) or a.dataset not in SETS[protocol]
            or (a.metric and a.dataset!='Isolet')):
        parser.error('Check dataset, metric and non-overlapping seed ranges')
    raw=load('SARCOS_full' if a.dataset=='SARCOS' and protocol=='MMTPL' else a.dataset,a.cache)
    key='_'.join((a.method,a.dataset,protocol))+('_lda' if a.metric else '')
    a.out.mkdir(parents=True,exist_ok=True)
    if a.validation_only:
        for seed in seeds:
            print(seed,one(raw,a.method,a.dataset,protocol,seed,not a.full_only,a.metric,True))
        return
    with (a.out/(key+'.csv')).open('w',newline='') as f:
        writer=None
        for seed in seeds:
            rows=one(raw,a.method,a.dataset,protocol,seed,not a.full_only,a.metric)
            if writer is None:
                writer=csv.DictWriter(f,fieldnames=list(rows[0]))
                writer.writeheader()
            writer.writerows(rows)
            f.flush()
            print(key,seed,[(r['part'],r['trial'],round(r['validation'],5)) for r in rows],flush=True)


if __name__=='__main__':
    main()
