"""Full-size SARCOS and RF1 holdouts for MMTPL (p=1).

Shared designs let us reuse the training graph across tasks. Process one
task at a time inside each gradient step to bound peak scratch memory.
The global columns remain coupled by the complete task graph.

Examples (from the repository root, Linux, single thread):

    export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
    c++ -O3 -std=c++17 -fPIC -shared -ffp-contract=off bench/large_step.cpp -o step.so
    c++ -O3 -std=c++17 -fPIC -shared bench/weber.cpp -o weber.so
    export MTPL_LARGE_LIB="$PWD/step.so" MTPL_WEBER_LIB="$PWD/weber.so"
    python bench/large_verify.py --cache .cache
    python bench/large.py RF1 --tree --robust --seed 60270 --out results/robust
    python bench/large.py RF1 --tree --seed 60270 --out results/control
    python bench/large.py SARCOS --tree --projected --overlap --seed 60270 --out results/ordinary

Omitting both libraries retains the NumPy implementation. The original
protocol uses ordinary standardization and brute force search. --tree
switches only the neighbor search, retaining exact distances and ties.
--projected prunes candidates using an orthogonal projection of training
features. The cutoff, distances and statistical model use all features.
--robust changes preprocessing: clip input features to their training
0.2 and 99.8 percentiles and re-standardize. This variant is intended
for RF1, whose lagged gauge readings contain extreme values. All target
values remain in the evaluation, including rare events.

--overlap adds a diagnostic on the same fitted model. test_rows counts
shared input rows once. seen_train_rows counts rows whose exact feature
vector also occurs in training. seen_dev_rows uses the union of training
and validation. unseen_* metrics use all remaining test rows, preserving
their multiplicities within the test set. The ordinary metrics use every
test row. Duplicate detection never uses target values.
"""
from confirm import plans, partition, load, metrics, predict
from fast_models import dot, norm
import csv
import os
from pathlib import Path
from time import perf_counter
import argparse
import numpy as np
from scipy import sparse as sp
from scipy.spatial.distance import cdist
from sklearn.neighbors import NearestNeighbors


def robust_inputs(xs):
    """Winsorize input tails using training rows, then restore unit scales.

    Input shares the common design across targets and has an intercept in
    its last column. No target values are modified or used here.
    """
    xt = xs[0][0]
    if (not np.all(xt[:,-1] == 1) or
            any(x is not group[0] and not np.array_equal(x,group[0])
                for group in xs for x in group)):
        raise ValueError('Expected common designs with a final bias column')
    lo,hi = np.quantile(xt,[.002,.998],axis=0)
    train = np.clip(xt,lo,hi)
    mu,scale = train.mean(axis=0),train.std(axis=0)
    mu[-1] = 0.
    scale[scale<1e-10] = 1.
    return [[(np.clip(group[0],lo,hi)-mu)/scale]*len(group) for group in xs]


def neighbors(x, z, training, tree=None):
    k = 5+int(training)
    if len(x) <= k:
        raise ValueError('Need at least seven training rows with the tie check')
    if tree is not None:
        dist, ids = tree.query(z,k+1,eps=0.,workers=1)
    else:
        dist, ids = NearestNeighbors(n_neighbors=k+1,algorithm='brute',n_jobs=1).fit(x).kneighbors(z)
    # Expand possible ties by direct computation. Standalone zero distances
    # are also recomputed to avoid the effects of roundoff in the Gram form.
    check = (dist[:,k]-dist[:,k-1]<1e-6)
    keep = np.flatnonzero(~check)
    i,j = np.repeat(keep,k), ids[keep,:k].reshape(-1)
    d = norm(z[i]-x[j])
    extras = []
    tied = np.flatnonzero(check)
    for batch in range(0,len(tied),128):
        b = tied[batch:batch+128]
        if tree is not None:
            # A duplicate at the fifth-neighbor boundary can be common.
            # The margin is only for candidate retrieval. Reapply the
            # original cutoff on directly recomputed Euclidean distances.
            radius = dist[b,k-1]*(1+1e-12)+1e-12
            groups = tree.query_ball_point(z[b],radius,eps=0.,workers=1,return_sorted=True)
            for row, group in zip(b,groups):
                indices = np.asarray(group,dtype=np.intp)
                raw = cdist(z[row:row+1],x[indices])[0]
                mask = raw<=np.partition(raw,k-1)[k-1]*(1+1e-14)
                indices = indices[mask]
                extras.append((np.full_like(indices,row),indices,raw[mask]))
            continue
        raw = cdist(z[b],x)
        u,v = np.nonzero(raw<=np.partition(raw,k-1,axis=1)[:,k-1,None]*(1+1e-14))
        extras.append((b[u],v,raw[u,v]))
    if extras:
        i,j,d = [np.concatenate(a) for a in zip((i,j,d),*extras)]
        order = np.argsort(i,kind='stable')
        i,j,d = i[order],j[order],d[order]
    if training:
        use = i!=j
        a = sp.csr_matrix((np.exp(-.01*d[use]), (i[use],j[use])),shape=(len(x),len(x)))
        w = sp.triu(a+a.T,1,format='coo')
        return w.row,w.col,w.data
    return z,i,j,np.exp(-.01*d)


def laplacian(i,j,w,b,reg,smooth):
    dist = norm(b[i]-b[j])
    a = sp.csr_matrix((reg*w/np.hypot(dist,smooth),(i,j)),shape=(len(b),len(b)))
    a = a+a.T
    deg = a.sum(axis=1).A1
    return sp.diags(deg)-a,deg


def train(x,ys,edges,p,*,warmup=None,local_only=False):
    """Warmup updates local factors in place using training data only.

    The local ablation transfers the global factors to each local row before
    freezing the global block at zero, preserving the full model's start.
    """
    i,j,w = edges
    t,d = len(ys),x.shape[1]
    h,k = np.triu_indices(t,1)
    reg = np.eye(d)
    reg[-1,-1] = .01
    slopes = np.linalg.solve(x.T@x+p.ridge*reg,x.T@np.stack(ys).T).T
    a = np.sign(slopes)*np.sqrt(np.abs(slopes)+.01)
    a[a==0] = .1
    global_b = slopes/a
    local = np.zeros((t,len(x),d))
    for m in range(t):
        local[m,:,-1] = p.local*(ys[m]-x@slopes[m])/a[m,-1]

    if warmup is not None:
        warmup(x,ys,edges,p,a,slopes,local)
    if local_only:
        local += global_b[:,None,:]
        global_b.fill(0.)
    native = os.environ.get('MTPL_LARGE_LIB')
    if native:
        from large_native import optimize
        return optimize(native,x,ys,edges,p,a,global_b,local,local_only=local_only)

    def obj(A,G,B):
        value = p.factor*np.linalg.norm(A,axis=0).sum()+p.l1*np.abs(G).sum()
        value += 2*p.fusion*norm(G[h]-G[k]).sum()
        for m in range(t):
            diff = dot(x*A[m],B[m]+G[m])-ys[m]
            value += diff@diff+p.l1*np.abs(B[m]).sum()+p.fusion*(w@norm(B[m,i]-B[m,j]))
        return value

    hist = [obj(a,global_b,local)]
    for outer in range(p.outer):
        eps = p.smooth/(outer+1)
        task_l,task_d = laplacian(h,k,np.full(len(h),2.),global_b,p.fusion,eps)
        graphs = [laplacian(i,j,w,b,p.fusion,eps) for b in local]
        u,v = global_b.copy(),local.copy()
        for _ in range(p.inner):
            update = task_l@u
            den = np.zeros_like(u)
            for m in range(t):
                z = x*a[m]
                gamma = 4*np.abs(z)*np.abs(z).sum(axis=1,keepdims=True)
                den[m] = gamma.sum(axis=0)
                step = 1/np.maximum(gamma+2*graphs[m][1][:,None],1e-12)
                grad = 2*(dot(z,v[m]+u[m])-ys[m])[:,None]*z
                update[m] += grad.sum(axis=0)
                b = v[m]-step*(grad+graphs[m][0]@v[m])
                v[m] = np.sign(b)*np.maximum(np.abs(b)-p.l1*step,0)
            if not local_only:
                eta = 1/np.maximum(den+2*task_d[:,None],1e-12)
                u -= eta*update
                u = np.sign(u)*np.maximum(np.abs(u)-p.l1*eta,0)
        # Cache sufficient statistics for the task factor update.
        gram = np.empty((t,d,d))
        rhs = np.empty((t,d))
        top = np.zeros(d)
        for m in range(t):
            z = x*(v[m]+u[m])
            top = np.maximum(top, np.abs(z).T@np.abs(z).sum(axis=1))
            gram[m] = z.T@z
            rhs[m] = z.T@ys[m]
        eta = .5/np.maximum(top,1e-12)
        new_a = a.copy()
        for _ in range(p.inner):
            new_a -= 2*eta*(np.einsum('tij,tj->ti',gram,new_a)-rhs)
            new_a *= np.maximum(1-p.factor*eta/np.maximum(np.linalg.norm(new_a,axis=0),1e-15),0)
        val = obj(new_a,u,v)
        if not np.isfinite(val):
            raise FloatingPointError()
        if val>hist[-1]:
            break
        a,global_b,local = new_a,u,v
        hist.append(val)
        if hist[-2]-val<=.001*hist[-2]:
            break
    return a,global_b,local,hist


def evaluate(model,q,means):
    a,u,v,_ = model
    return np.concatenate([predict((b+g)*factor,q)+mu for factor,b,g,mu in zip(a,v,u,means)])


def overlap_diagnostic(designs, targets, pred):
    """Compare identical shared feature rows after common training scaling."""
    def keys(a):
        return (row.tobytes() for row in np.ascontiguousarray(a + 0.,dtype=float))

    train, val, test = designs
    seen = set(keys(train))
    test_keys = list(keys(test))
    in_train = sum(k in seen for k in test_keys)
    seen.update(keys(val))
    unseen = np.array([k not in seen for k in test_keys])
    out = dict(test_rows=len(test), seen_train_rows=in_train,
               seen_dev_rows=int((~unseen).sum()), unseen_rows=int(unseen.sum()))
    if unseen.any():
        yhat = pred.reshape(len(targets),len(test))[:,unseen].ravel()
        stats = metrics([y[unseen] for y in targets],yhat)
    else:
        stats = dict(rmse=np.nan,mae=np.nan,nmse=np.nan,undefined=len(targets))
    out.update({'unseen_'+k:v for k,v in stats.items()})
    return out


def run(raw,name,seed,robust=False,tree_search=False,overlap=False,projected=False):
    xs,ys = partition(*raw,name,'MMTPL',seed)
    designs = [group[0] for group in xs]
    start = perf_counter()
    if robust:
        xs = robust_inputs(xs)
    x = xs[0][0]
    tree = None
    if projected:
        from large_neighbors import ProjectedIndex
        tree = ProjectedIndex(x)
    elif tree_search:
        from scipy.spatial import cKDTree
        tree = cKDTree(x)
    edges = neighbors(x,x,True,tree)
    val = neighbors(x,xs[1][0],False,tree)
    means = [y.mean() for y in ys[0]]
    y0 = [y-mu for y,mu in zip(ys[0],means)]
    setup = perf_counter()-start
    scores = []
    best = np.inf
    for p in plans(name):
        start = perf_counter()
        result = train(x,y0,edges,p)
        dt = perf_counter()-start
        score = metrics(ys[1],evaluate(result,val,means))['rmse']
        scores.append(score)
        if score<best:
            best,model,params,seconds = score,result,p,dt
        del result
    test = neighbors(x,xs[2][0],False,tree)
    pred = evaluate(model,test,means)
    m = metrics(ys[2],pred)
    if overlap:
        m.update(overlap_diagnostic(designs,ys[2],pred))
    h = model[-1]
    return dict(method='MMTPL',dataset=name,part='full',seed=seed,cap=0,
                n_train=sum(map(len,ys[0])),n_val=sum(map(len,ys[1])),n_test=sum(map(len,ys[2])),
                **m,full_validation_rmse=best,validation_grid='|'.join(f'{s:.8g}' for s in scores),
                **vars(params),steps=len(h)-1,initial=h[0],final=h[-1],fit_s=seconds,setup_s=setup)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('name',choices=('SARCOS','RF1'))
    ap.add_argument('--cache',default='.cache')
    ap.add_argument('--repeats',type=int,default=10)
    ap.add_argument('--out',default='results/confirm')
    ap.add_argument('--seed',type=int,default=30270)
    ap.add_argument('--robust',action='store_true',help='Training-only input winsorization')
    ap.add_argument('--tree',action='store_true',help='Exact cKDTree for the shared design')
    ap.add_argument('--projected',action='store_true',help='Use a projected index with exact distance checks')
    ap.add_argument('--overlap',action='store_true',help='Also score test inputs absent from train and validation')
    args=ap.parse_args()
    if args.repeats<1:
        ap.error('Use at least one repeat')
    raw=load('SARCOS_full' if args.name=='SARCOS' else args.name,args.cache)
    path=Path(args.out)/f'MMTPL_{args.name}_all.csv'
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',newline='') as f:
        for idx in range(args.repeats):
            r=run(raw,args.name,args.seed+idx,args.robust,args.tree,args.overlap,args.projected)
            if args.robust or args.tree or args.projected:
                r.update(robust_inputs=int(args.robust),tree=int(args.tree or args.projected),
                         projected=int(args.projected),
                         native=int(bool(os.environ.get('MTPL_LARGE_LIB'))))
            if idx==0:
                writer=csv.DictWriter(f,fieldnames=r.keys())
                writer.writeheader()
            writer.writerow(r)
            f.flush()
            print(idx,r['rmse'],r['setup_s'],r['fit_s'],flush=True)
