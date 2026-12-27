"""Optional nonlinear input maps on 10 paired holdouts of MTPL.

Each training-fold map is fixed before the validation or test split is
transformed. Report a matched ridge control on exactly the same features.
"""
from repeated import partition, load, Graph, fit, Params, queries, metrics
from fast_models import native_predict as predict
import numpy as np
import argparse
from scipy.spatial.distance import cdist
from pathlib import Path
import csv


def maps(train,query,name):
    xout, zout = [],[]
    for x,z in zip(train,query):
        d=x.shape[1]-1
        y=np.vstack([x[:,:d],z[:,:d]])
        if name=='SARCOS':
            i,j=np.triu_indices(d)
            v=np.column_stack((y*np.sqrt(2/d),y[:,i]*y[:,j]*np.sqrt(1+(i!=j))/d))
        else:
            # RBF Nystrom features from 384 training landmarks per task.
            anchors=x[:384,:d]
            scale=np.mean(np.sum(anchors**2,axis=1))
            sim=np.exp(-cdist(y,anchors,'sqeuclidean')/scale)
            s,u=np.linalg.eigh(sim[:len(anchors)])
            v=sim@(u/np.sqrt(np.maximum(s,1e-6)))
        v=np.column_stack([v,np.ones(len(v))])
        xout.append(v[:len(x)])
        zout.append(v[len(x):])
    return xout,zout


def play(train,y,query,truth,name,params):
    x,z=maps(train,query,name)
    g=Graph(x,y,'MTPL')
    q=queries(g,z)
    errs=[]
    for p in params:
        th,h=fit(g,p)
        pred=predict(th,q)
        # Ridge uses the same penalty on all columns except for the bias.
        reg=np.eye(x[0].shape[1])
        reg[-1,-1]=.01
        ctl=np.concatenate([t@np.linalg.solve(u.T@u+p.ridge*reg,u.T@v)
                            for u,v,t in zip(x,y,z)])
        errs.append((metrics(truth,pred),metrics(truth,ctl),h))
    return errs


def run(raw,name,seed):
    xs,ys=partition(*raw,name,'MTPL',seed,scaled_pca=False)
    params=[Params(r,0,.65,1/64,.25,1/64,11,outer=4,inner=3)
            for r in (.03,.3)]
    scores=play(xs[0],ys[0],xs[1],ys[1],name,params)
    i=int(np.argmin([entry[0]['rmse'] for entry in scores]))
    x=[np.vstack(u) for u in zip(xs[0],xs[1])]
    y=[np.concatenate(v) for v in zip(ys[0],ys[1])]
    m,r,h=play(x,y,xs[2],ys[2],name,[params[i]])[0]
    return dict(dataset=name,seed=seed,feature='degree2' if name=='SARCOS' else 'rbf384',
                ridge=params[i].ridge,validation=scores[i][0]['rmse'],steps=len(h)-1,
                initial=h[0],final=h[-1],**m,**{'ridge_'+k:v for k,v in r.items()})


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--cache',default='.cache')
    ap.add_argument('--repeats',type=int,default=10)
    args=ap.parse_args()
    Path('results').mkdir(exist_ok=True)
    with open('results/nonlinear.csv','w',newline='') as f:
        for name in ['SARCOS','Isolet']:
            raw=load(name,args.cache)
            for i in range(args.repeats):
                row=run(raw,name,30270+i)
                if name=='SARCOS' and not i:
                    w=csv.DictWriter(f,fieldnames=row.keys())
                    w.writeheader()
                w.writerow(row)
                f.flush()
                print(name,i,row['rmse'],flush=True)
