"""Validation-only tuning of MTPL and MMTPL with a separate final refit.

The default comparison evaluates the original refine.py grid, a matched
continuation schedule, extra train-only initializers and optional Optuna TPE.
Each ablation has its own study. Only frozen choices reach the test scorer.
"""
from repeated import load, partition, SETS
from refine import Fold, Trial, trials
from fast_models import fit, metrics, native_predict, start
from initializers import posterior
from collections import OrderedDict
from dataclasses import dataclass, replace, asdict
from pathlib import Path
from time import perf_counter
import argparse
import csv
import numpy as np


@dataclass(frozen=True)
class Config:
    trial: Trial
    warm: int = 0
    fraction: float = .1


def candidates(name):
    """Additional warm starts. No response outside the fit fold enters here."""
    base = trials(name)
    p = base[0].param
    if name == 'Sales':
        # Include the stronger ridge shrinkage used before the EB grid.
        from confirm import plans
        added = [Trial('ridge',q,1.) for q in plans(name)]
    elif name in ('School','Parkinsons','Computer'):
        # Compare stronger covariance shrinkage with longer EB adaptation.
        added = [Trial('pooled',replace(p, local=.01),.15, 4.),
                 Trial('pooled',replace(p, local=.05),.25, 64.)]
    elif name == 'SARCOS':
        added = [Trial('tangent',replace(p, rank=14),.2,k,.003) for k in (.5,2.)]
    elif name == 'Isolet':
        added = [Trial('tangent',replace(p, ridge=256, rank=11),.25,k,.025)
                 for k in (.5,2.)]
    else:
        added = [Trial('tangent',replace(p, ridge=4),.25,1.,.3),
                 Trial('ridge',replace(p, ridge=64, local=.02),.35)]
    return base + added


class CachedFold(Fold):
    """Share fixed graph and training-only factors across nearby trials."""
    def __init__(self,*args):
        super().__init__(*args)
        self.starts = OrderedDict()

    def pair(self,t):
        p = t.param
        key = t.init,t.arg,t.reg,p.ridge,p.local,p.share,p.rank
        if key not in self.starts:
            if t.init=='pooled':
                slopes = posterior(self.g.xs,self.response,int(t.arg),np.inf)
                slopes[:,-1] -= self.means
                pair = start(self.g,p,slopes)
            else:
                pair,_ = self.initialize(t)
            self.starts[key] = pair
            if len(self.starts)>5:
                self.starts.popitem(last=False)
        self.starts.move_to_end(key)
        return self.starts[key]

    def score(self,cfg,part,target,*,checkpoint=None,capture=None):
        start_time = perf_counter()
        if checkpoint is None:
            t = cfg.trial
            info = {}
            theta,h = fit(self.g,t.param,part,initial_pair=self.pair(t),rate=t.rate,
                          warm_steps=cfg.warm,warm_fraction=cfg.fraction,diagnostics=info)
            if np.any(np.diff(h)>0) or not np.isfinite(h).all():
                raise ArithmeticError('Target objective did not descend')
            info.update(initial=h[0], final=h[-1])
        else:
            theta,info = checkpoint
        pred = native_predict(theta,self.query)+self.offset
        out = metrics(target,pred)
        if not np.isfinite(out['rmse']):
            raise ArithmeticError('Nonfinite validation or test error')
        if capture is not None:
            capture(out['rmse'],theta,info)
        return dict(**out, **info, fit_predict_s=perf_counter()-start_time)


def propose(trial,pool):
    """The template fixes initial factors. Tune penalty ratios on log scales."""
    t = pool[trial.suggest_int('template',0,len(pool)-1)]
    p = t.param
    settings = {k:getattr(p,k)*trial.suggest_float(k,1/16,16.,log=True)
                for k in ('factor','fusion','l1')}
    settings['outer'] = trial.suggest_int('outer',1,4)
    rate = trial.suggest_float('rate',.05,1.,log=True)
    warm = trial.suggest_int('warm_steps',0,2)
    return Config(replace(t,param=replace(p,**settings),rate=rate),warm)


def describe(cfg):
    t = cfg.trial
    return dict(init=t.init,arg=t.arg,reg=t.reg,rate=t.rate,**asdict(t.param),
                warm=cfg.warm,fraction=cfg.fraction)


def select(fold,validation,name,part,seed,extra,*,retained=None):
    """Return stage winners and the search trace. No test arguments."""
    if extra<0:
        raise ValueError('extra must be nonnegative')
    pool = candidates(name)
    count = len(trials(name))
    configs,trace = [],[]
    winners = {}
    tic = perf_counter()

    def evaluate(c,stage):
        def capture(score,theta,info):
            # All winner sets are unions of whole sources. Keep at most
            # one model per source, breaking exact ties in trial order.
            key = part,stage
            if key not in retained or score < retained[key][0]:
                retained[key] = score,len(trace),(theta,info)
        values = fold.score(c,part,validation,capture=capture if retained is not None else None)
        configs.append(c)
        trace.append(dict(index=len(trace),source=stage,validation=values['rmse'],
                          **describe(c),elapsed_s=perf_counter()-tic,**values))
        return float(values['rmse'])

    def record(stage,first=0):
        i = min(range(first,len(trace)),key=lambda j:trace[j]['validation'])
        winners[stage] = (configs[i],i,trace[i]['validation'],perf_counter()-tic)

    for t in pool[:count]:
        evaluate(Config(t),'v2')
    record('v2')
    # Replace the first iteration rather than increasing the outer budget.
    for t in pool[:count]:
        q = replace(t,param=replace(t.param,outer=t.param.outer-1))
        evaluate(Config(q,1),'schedule')
    record('schedule',count)
    for t in pool[count:]:
        evaluate(Config(t,1),'start')
    record('warm')

    if extra:
        import optuna
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        study = optuna.create_study(direction='minimize',
                                    sampler=optuna.samplers.TPESampler(seed=seed,n_startup_trials=3))
        # Replay the exact parameterization of every fixed trial to seed TPE.
        for j,cfg in enumerate(configs):
            t = cfg.trial
            idx = j if j<count else j-count
            values = dict(template=idx,factor=1.,fusion=1.,l1=1.,outer=t.param.outer,
                          rate=t.rate,warm_steps=cfg.warm)
            study.enqueue_trial(values)
            tr = study.ask()
            if propose(tr,pool)!=cfg:
                raise AssertionError('Inconsistent incumbent')
            study.tell(tr,trace[j]['validation'])
        for _ in range(extra):
            tr = study.ask()
            study.tell(tr,evaluate(propose(tr,pool),'tpe'))
        record('optuna')
    return winners,trace


def experiment(raw,method,name,protocol,seed,extra,parts=('full',),metric=False,
               validation_only=False,*,reuse_bytes=32*1024**2):
    if name not in SETS[protocol] or (metric and name!='Isolet'):
        raise ValueError('Incompatible data or metric')
    if not isinstance(reuse_bytes,(int,np.integer)) or reuse_bytes<0:
        raise ValueError('Expected a nonnegative checkpoint budget')
    cap = 2000 if protocol=='MMTPL' and name in ('SARCOS','RF1') else None
    tic = perf_counter()
    x,y = partition(*raw,name,protocol,seed,cap,scaled_pca=False)
    dev = CachedFold(x[0],y[0],x[1],name,method,metric)
    setup = perf_counter()-tic
    info = dict(method=method,dataset=name,protocol=protocol,seed=seed,cap=cap or 0,
                metric=int(metric),n_train=dev.g.n,n_val=sum(map(len,y[1])))
    # The journal protocol keeps the original training fold. The conference
    # protocol refits on more observations and cannot use these checkpoints.
    parts = tuple(parts)
    estimate = (3+int(extra>0))*len(parts)*dev.g.n*dev.g.d*8
    reuse = protocol=='MMTPL' and not validation_only and estimate<=reuse_bytes
    retained = {} if reuse else None
    chosen,logs,sources = {},[],{}
    for part in parts:
        chosen[part],trace = select(dev,y[1],name,part,seed,extra,retained=retained)
        sources[part] = [r['source'] for r in trace]
        logs.extend(dict(**info,part=part,**r) for r in trace)
    if validation_only:
        return [],logs
    del dev
    tic = perf_counter()
    if protocol=='MTPL':
        train = [np.vstack(pair) for pair in zip(x[0],x[1])]
        response = [np.concatenate(pair) for pair in zip(y[0],y[1])]
    else:
        train,response = x[0],y[0]
    final = CachedFold(train,response,x[2],name,method,metric)
    setup_test = perf_counter()-tic
    rows = []
    for part,stages in chosen.items():
        evaluated = {}
        for stage,(config,i,val,cost) in stages.items():
            if config not in evaluated:
                checkpoint = None
                if reuse:
                    best,idx,checkpoint = retained[part,sources[part][i]]
                    if idx!=i or val!=best:
                        raise AssertionError('Unexpected validation checkpoint')
                evaluated[config] = final.score(config,part,y[2],checkpoint=checkpoint)
            rows.append(dict(**info,n_refit=final.g.n,n_test=sum(map(len,y[2])),part=part,
                             stage=stage,index=i,validation=val,setup_s=setup,search_s=cost,
                             refit_setup_s=setup_test,reused=int(reuse),
                             **describe(config),**evaluated[config]))
    return rows,logs


def save(path,rows):
    if not rows:
        return
    tmp = path.with_suffix('.tmp')
    with tmp.open('w',newline='') as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('method',choices=SETS)
    p.add_argument('dataset')
    p.add_argument('--cache',default='.cache')
    p.add_argument('--out',type=Path,default=Path('results/tuning'))
    p.add_argument('--seed',type=int,default=70270)
    p.add_argument('--repeats',type=int,default=10)
    p.add_argument('--extra',type=int,default=6,help='Additional TPE proposals, 0 disables Optuna')
    p.add_argument('--pr',action='store_true',help='Use PR protocol for MTPL')
    p.add_argument('--metric',action='store_true',help='Supervised Isolet metric')
    p.add_argument('--ablations',action='store_true')
    p.add_argument('--validation-only',action='store_true')
    p.add_argument('--reuse-mib',type=int,default=32,
                   help='MiB for journal-protocol winner coefficients per split, 0 disables')
    p.add_argument('--overwrite',action='store_true',help='Replace existing study logs')
    a = p.parse_args()
    protocol = 'MMTPL' if a.pr else a.method
    if (a.repeats<1 or a.extra<0 or a.reuse_mib<0 or a.dataset not in SETS[protocol] or
            (a.metric and a.dataset!='Isolet') or not 0<=a.seed<2**32-a.repeats+1):
        p.error('Invalid settings, see --help')
    name = 'SARCOS_full' if protocol=='MMTPL' and a.dataset=='SARCOS' else a.dataset
    raw = load(name,a.cache)
    parts = ('full','global','local') if a.ablations else ('full',)
    stem = f'{a.method}_{a.dataset}_{protocol}_{a.seed}'
    if a.metric:
        stem += '_lda'
    if a.validation_only:
        stem += '_validation'
    a.out.mkdir(parents=True,exist_ok=True)
    if not a.overwrite and any((a.out/(stem+suffix)).exists()
                               for suffix in ('.csv','_trials.csv')):
        p.error('Existing study. Use a different output directory or --overwrite.')
    rows,logs = [],[]
    for seed in range(a.seed,a.seed+a.repeats):
        result,trace = experiment(raw,a.method,a.dataset,protocol,seed,a.extra,
                                  parts,a.metric,a.validation_only,reuse_bytes=a.reuse_mib*1024**2)
        rows.extend(result)
        logs.extend(trace)
        save(a.out/(stem+'_trials.csv'),logs)
        save(a.out/(stem+'.csv'),rows)
        print(stem,seed,round(min(r['validation'] for r in trace),6),flush=True)


if __name__=='__main__':
    main()
