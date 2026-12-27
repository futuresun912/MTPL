"""Optional empirical Bayes initialization for many short, related tasks.

Fit a Gaussian distribution over linear coefficients on training tasks
with EM. Transfer its posterior means into MTPL or MMTPL, then optimize
the same penalized objective. The posterior itself is reported as a control.
"""
from confirm import partition, load, Graph, Params, fit, queries, metrics, predict
from pathlib import Path
import argparse
import csv
import numpy as np


def empirical_bayes(x,y,steps):
    d = x[0].shape[1]
    gram = np.stack([a.T@a for a in x])
    xy = np.stack([a.T@b for a,b in zip(x,y)])
    mu = np.linalg.solve(gram.sum(axis=0)+.001*np.eye(d),xy.sum(axis=0))
    sigma = np.mean(np.concatenate([b-a@mu for a,b in zip(x,y)])**2)
    cov = np.eye(d)*sigma/d
    n = sum(map(len,y))
    for _ in range(steps):
        precision = np.linalg.inv(cov+1e-8*np.eye(d))
        post = np.linalg.inv(precision+gram/sigma)
        w = np.einsum('tij,tj->ti',post,xy/sigma+precision@mu)
        mu = w.mean(axis=0)
        cov = post.mean(axis=0)+(w-mu).T@(w-mu)/len(w)
        loss = sum(np.sum((b-a@v)**2) for a,b,v in zip(x,y,w))
        sigma = max(1e-8,(loss+np.sum(gram*post))/n)
    return w


def evaluate(x,y,z,truth,method,options):
    g = Graph(x,y,method)
    q = queries(g,z)
    output = []
    for it,p in options:
        w = empirical_bayes(x,y,it)
        control = np.concatenate([a@b for a,b in zip(z,w)])
        init = metrics(truth,control)
        theta,h = fit(g,p,initial_slopes=w)
        err = metrics(truth,predict(theta,q))
        output.append(dict(em_steps=it,**vars(p),**err,steps=len(h)-1,initial=h[0],final=h[-1],
                           warm_rmse=init['rmse'],warm_mae=init['mae'],warm_nmse=init['nmse']))
    return output


def run(raw,method,name,seed,extended=False):
    xs,ys = partition(*raw,name,method,seed)
    grid = [(8,Params(1,0,0,1/16,16,.25,7,5,3,.01)),
            (30,Params(1,0,0,.25,64,.0625,11,5,3,.01)),
            (30,Params(1,0,0,1/16,4,.25,7,5,3,.05))]
    if extended:
        # Validation may prefer an early iterate on small tasks.
        # Even the shortest candidate applies both alternating updates.
        grid += [(30,Params(1,0,.01,1/64,16,.0625,11,1,1,.001)),
                 (60,Params(1,0,.01,1/16,64,.0625,11,2,1,.001))]
    val = evaluate(xs[0],ys[0],xs[1],ys[1],method,grid)
    best = int(np.argmin([row['rmse'] for row in val]))
    if method=='MTPL':
        train=[np.vstack(u) for u in zip(xs[0],xs[1])]
        y=[np.concatenate(u) for u in zip(ys[0],ys[1])]
    else:
        train,y=xs[0],ys[0]
    test = evaluate(train,y,xs[2],ys[2],method,[grid[best]])[0]
    return dict(method=method,dataset=name,seed=seed,validation=val[best]['rmse'],**test)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--cache',default='.cache')
    parser.add_argument('--repeats',type=int,default=10)
    parser.add_argument('--extended',action='store_true')
    args=parser.parse_args()
    Path('results').mkdir(exist_ok=True)
    path = 'results/early_stop.csv' if args.extended else 'results/warm_start.csv'
    with open(path,'w',newline='') as f:
        writer=None
        for method in ['MTPL','MMTPL']:
            for name in (['Computer','School','Parkinsons','Sales'] if method=='MTPL' else ['Computer','Parkinsons']):
                raw=load(name,args.cache)
                for i in range(args.repeats):
                    row=run(raw,method,name,(50270 if args.extended else 40270)+i,args.extended)
                    if writer is None:
                        writer=csv.DictWriter(f,fieldnames=row.keys())
                        writer.writeheader()
                    writer.writerow(row)
                    f.flush()
                    print(method,name,i,row['rmse'],row['warm_rmse'],flush=True)
