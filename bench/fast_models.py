"""Batched CPU implementation for repeated holdouts of MTPL and MMTPL (p=1 or MMTPL p=1/2).

Minimize SSE + regularizers in the original MATLAB argument order. Train on
a sparse edge list. Use a diagonal majorizer in the coefficient block and
a short gradient solve for the factors. Accept only exact objective descent.
Arrays here use observations in rows; the MATLAB functions use columns.
"""
import os
from functools import lru_cache
from copy import copy
from dataclasses import dataclass, replace
import numpy as np
import scipy.sparse as sp
from scipy.spatial.distance import cdist


def dot(a, b):
    return np.einsum('ij,ij->i', a, b)


def norm(a):
    return np.sqrt(dot(a, a))


def _finite(a):
    return a.dtype.kind in 'fiu' and np.isfinite(a).all()


def neighbors(x, query, k=5, self_query=False):
    """Return all tied neighbors in batches, excluding only the same row."""
    ii, jj, dd = [], [], []
    k = min(k, len(x) - int(self_query))
    if k < 1:
        raise ValueError('Insufficient training observations')
    if k == 5 and len(x) >= 128 and len(query) >= 24:
        path = os.environ.get('MTPL_EDGE_LIB')
        if path:
            from edge_ops import nearest5
            packed = nearest5(path, x, query, self_query)
            if packed is not None:
                return packed
    for start in range(0, len(query), 384):
        z = query[start:start+384]
        dist = cdist(z, x, 'sqeuclidean')
        if self_query:
            dist[np.arange(len(z)), start + np.arange(len(z))] = np.inf
        kth = np.partition(dist, k-1, axis=1)[:, k-1]
        i, j = np.nonzero(dist <= kth[:, None]*(1+2e-14))
        ii.append(i+start)
        jj.append(j)
        dd.append(np.sqrt(dist[i, j]))
    return np.concatenate(ii), np.concatenate(jj), np.concatenate(dd)


def _grouped(xs, qs, self_query=False):
    """Return flattened edges for many short, equally sized tasks.

    Keep the same per-task cdist arithmetic. Batch only the reductions and
    index construction. Never replace the existing shared-design fast path.
    """
    if len(xs) < 8 or len(qs) != len(xs):
        return None
    n, m = len(xs[0]), len(qs[0])
    if n <= int(self_query) or m == 0 or n*m*len(xs) > 1_048_576:
        return None
    if (any(len(x) != n or len(q) != m for x, q in zip(xs, qs)) or
            any(np.asarray(x).dtype.itemsize > 8 for block in (xs, qs) for x in block) or
            any(xs[t] is xs[t-1] and qs[t] is qs[t-1] for t in range(1, len(xs)))):
        return None
    dist = np.empty((len(xs), m, n))
    for x, q, out in zip(xs, qs, dist):
        cdist(q, x, 'sqeuclidean', out=out)
    if self_query:
        idx = np.arange(n)
        dist[:, idx, idx] = np.inf
    k = min(5, n-int(self_query))
    kth = np.partition(dist, k-1, axis=2)[:, :, k-1]
    task, i, j = np.nonzero(dist <= kth[:, :, None]*(1+2e-14))
    return i+task*m, j+task*n, np.exp(-.01*np.sqrt(dist[task, i, j]))


class Graph:
    """Leading T coefficient rows are global, followed by the local rows.

    Supply a design and one response vector per task, with at least two
    observations for the leave-self-out graph. Keep inputs fixed after
    construction. Repeated references to the same design share neighbors.
    """
    def __init__(self, xs, ys, method):
        if method not in ('MTPL', 'MMTPL'):
            raise ValueError(method)
        xs, ys = list(map(np.asarray, xs)), list(map(np.asarray, ys))
        if (not xs or len(xs) != len(ys)
                or any(x.ndim != 2 or len(x) < 2 or y.shape != (len(x),)
                       for x, y in zip(xs, ys))):
            raise ValueError('Expected one 2D design and matching response vector per task')
        self.method = method
        self.p = 1.
        self.xs, self.ys = xs, ys
        self.x = np.vstack(xs)
        self.y = np.concatenate(ys)
        if not self.x.shape[1] or not _finite(self.x) or not _finite(self.y):
            raise ValueError('Expected finite real observations and at least one feature')
        self.n, self.d = self.x.shape
        self.T = len(xs)
        ns = np.array(list(map(len, xs)))
        # Small equal-length tasks can use one strided batched multiply.
        self.equal = bool(np.all(ns == ns[0]))
        self.start = ns.cumsum()-ns
        self.task = np.repeat(np.arange(self.T), ns)
        self.R = sp.csr_matrix((np.ones(self.n), self.task, np.arange(self.n+1)),
                               shape=(self.n, self.T))
        # Identical designs in multi-target regression share neighbor indices.
        rows, cols, weights = [], [], []
        grouped = _grouped(xs, xs, True)
        if grouped is not None:
            i, j, w = grouped
            rows.append(i+self.T)
            cols.append(j+self.T)
            weights.append(w)
        else:
            for t, x in enumerate(xs):
                if not t or x is not xs[t-1]:
                    i, j, dist = neighbors(x, x, self_query=True)
                offset = self.T+self.start[t]
                rows.append(i+offset)
                cols.append(j+offset)
                weights.append(np.exp(-.01*dist))
        if method == 'MMTPL':
            i, j = np.triu_indices(self.T, 1)
            rows.append(i)
            cols.append(j)
            weights.append(2*np.ones(len(i)))
        a = sp.csr_matrix((np.concatenate(weights), (np.concatenate(rows),
                          np.concatenate(cols))), shape=(self.T+self.n,)*2)
        if not _finite(a.data) or np.any(a.data <= 0):
            raise ValueError('Invalid graph weights. Rescale the training design')
        s = sp.triu(a+a.T, 1, format='coo')
        self.i, self.j, self.w = s.row, s.col, s.data
        # Fixed sparsity pattern. Every edge occurs once per direction.
        # The CSR values index the undirected weight vector, including edge 0.
        self.stream = None
        self._active = None
        path = os.environ.get('MTPL_EDGE_LIB')
        if path:
            from edge_ops import Edges
            self.stream = Edges(path, self.T+self.n, self.i, self.j)
            return
        ids = np.arange(len(self.w),dtype=np.intp)
        self.links = sp.csr_matrix((np.tile(ids,2), (np.r_[self.i,self.j],
                                                    np.r_[self.j,self.i])),shape=a.shape)

    def with_power(self, p):
        """Reuse the graph and training data, changing only MMTPL's exponent.

        w stores the sum of both directions of a symmetric graph. Apply
        the power to each direction *before* combining in Eq. (12).
        """
        if self.method != 'MMTPL' or p not in (.5, 1.):
            raise ValueError('Use MMTPL with exponent 1 or 1/2')
        g = copy(self)
        g.p = p
        if p == .5:
            g.half_weights = np.sqrt(2*self.w)
        return g

    def fusion_norm(self, dist):
        if self.p == 1:
            return self.w @ dist
        return (self.half_weights @ np.sqrt(dist))**2

    def _restricted(self, part):
        """Skip differences between frozen zeros, preserving full edge order."""
        if self.stream is None or part == 'full' or (part == 'local' and self.method == 'MTPL'):
            return self
        # The CSR upper triangle places task-task edges first. Keep the
        # full path if a caller provided a different ordering or mixed edge.
        cut = self.T*(self.T-1)//2 if self.method == 'MMTPL' else 0
        if np.any(self.j[:cut] >= self.T) or np.any(self.i[cut:] < self.T):
            return self
        g = copy(self)
        g._active = slice(0, cut) if part == 'global' else slice(cut, None)
        g.stream = copy(self.stream)
        g.stream.i = self.stream.i[g._active]
        g.stream.j = self.stream.j[g._active]
        return g

    def dist(self, coef):
        if self.stream is not None:
            values = self.stream.dist(coef)
            if self._active is None:
                return values
            result = np.zeros(len(self.w))
            result[self._active] = values
            return result
        result = np.empty(len(self.w))
        for pos in range(0, len(result), 32768):
            idx = slice(pos, pos+32768)
            delta = coef[self.i[idx]]
            delta -= coef[self.j[idx]]
            result[idx] = norm(delta)
        return result

    def laplacian(self, dist, gamma, smooth):
        if self._active is not None and self.p == 1:
            keep = self._active
            u = gamma*self.w[keep]/np.hypot(dist[keep], smooth)
            return self.stream.laplacian(u)
        delta = np.hypot(dist, smooth)
        if self.p == 1:
            u = gamma*self.w/delta
        else:
            # Retain the common factor for *all* global and local edges.
            root = np.sqrt(delta)
            u = gamma*(self.half_weights @ root)*self.half_weights/(delta*root)
        if self.stream is not None:
            # At p=1/2 even a zero difference contributes after smoothing.
            # Restrict only after evaluating the original normalization.
            return self.stream.laplacian(u if self._active is None else u[self._active])
        loc = self.links
        a = sp.csr_matrix((u[loc.data],loc.indices,loc.indptr),shape=loc.shape)
        degree = a.sum(axis=1).A1
        return sp.diags(degree)-a, degree


@dataclass(frozen=True)
class Params:
    ridge: float
    share: float
    local: float
    factor: float
    fusion: float
    l1: float
    rank: int = 7
    outer: int = 5
    inner: int = 4
    smooth: float = .1

    def __post_init__(self):
        if (not all(isinstance(v, (int, np.integer)) for v in (self.rank, self.outer, self.inner))
                or self.rank < 1 or min(self.outer, self.inner) < 0):
            raise ValueError('Expected positive rank and nonnegative integer iteration counts')
        values = np.asarray([self.ridge, self.share, self.local, self.factor,
                             self.fusion, self.l1, self.smooth])
        if (values.ndim != 1 or not _finite(values) or self.smooth <= 0
                or min(self.ridge, self.factor, self.fusion, self.l1) < 0):
            raise ValueError('Expected finite settings, positive smoothing and nonnegative penalties')


def start(g, p, initial_slopes=None):
    """Training-only shrinkage initialization with an optional local residual.

    At MTPL rank one the single direction carries the task slope. Project
    local intercept corrections onto that direction in coefficient space.
    """
    x, y, d = g.x, g.y, g.d
    if initial_slopes is None:
        reg = np.eye(d)
        reg[-1,-1] = .01
        base = np.linalg.solve(x.T@x + p.ridge*reg, x.T@y) * p.share
        w = np.stack([base + np.linalg.solve(a.T@a + p.ridge*reg, a.T@(b-a@base))
                      for a,b in zip(g.xs, g.ys)])
    else:
        w = np.asarray(initial_slopes)
        if w.shape != (g.T,d) or not _finite(w):
            raise ValueError("Bad initial slopes")
        w = w.astype(float, copy=False)
    res = y-dot(x, w[g.task])
    # Local linear corrections are represented along the bias direction.
    # Neighbor interpolation at inference operates on learned full weights.
    if g.method == 'MMTPL':
        a = np.sign(w)*np.sqrt(np.abs(w)+.01)
        a[a == 0] = .1
        f = np.zeros((g.n+g.T, d))
        f[:g.T] = w/a
        f[g.T:, -1] = p.local*res/a[g.task,-1]
    elif p.rank == 1:
        scale = np.sqrt(np.hypot.reduce(w, axis=1))
        active = scale > 0
        a = np.zeros_like(w, dtype=float)
        a[active] = w[active]/scale[active, None]
        a[~active, -1] = 1.
        projection = a[:, -1]/dot(a, a)
        f = np.r_[scale, p.local*res*projection[g.task]]
        return a[:, :, None], f[:, None]
    else:
        k = p.rank
        a = np.zeros((g.T,d,k))
        u,s,_ = np.linalg.svd(w.T, full_matrices=False)
        r = min(k-1,len(s))
        a[:,:,:r] = u[:,:r]*np.sqrt(s[:r]+1e-8)
        a[:,-1,-1] = max(1., np.std(res)**.5)
        f = np.zeros((g.n+g.T,k))
        f[:g.T,:r] = (w@u[:,:r])/np.sqrt(s[:r]+1e-8)
        missing = w-f[:g.T,:r]@a[0,:,:r].T
        idx = np.argmax(np.abs(f[:g.T,:r]),axis=1)
        v = f[np.arange(g.T),idx]
        ok = abs(v)>1e-10
        a[np.where(ok)[0],:,idx[ok]] += missing[ok]/v[ok,None]
        # A task can be orthogonal to the entire retained subspace.
        # Use its own leading direction instead of dividing by zero.
        for t in np.flatnonzero(~ok):
            if np.any(w[t]):
                scale = np.sqrt(np.hypot.reduce(w[t]))
                a[t,:,0] = w[t]/scale
                f[t,:r] = 0.
                f[t,0] = scale
        f[g.T:,-1] = p.local*res/a[g.task,-1,-1]
    return a, f


def design(g, a):
    if g.method == 'MMTPL':
        return g.x*a[g.task]
    if g.equal:
        return (g.x.reshape(g.T,-1,g.d)@a).reshape(g.n,-1)
    return np.vstack([x@b for x,b in zip(g.xs,a)])


def combine(g, f):
    return f[g.T:] + f[g.task]


def factors(g, a):
    if g.method == 'MMTPL':
        return np.linalg.norm(a,axis=0).sum()
    # A minimizes ||A||^2 + sum ||C_t-A||^2 for C_t=A+B_t fixed.
    common = a.sum(axis=0)/(g.T+1)
    return np.sum((a-common)**2)+np.sum(common**2)


def objective(g, a, f, p, *, dist=None):
    path = os.environ.get('MTPL_FACTOR_LIB')
    if path:
        from fast_factor import block
        r = block(path, g, a, f, p)
    else:
        z = design(g,a)
        r = dot(z,combine(g,f))-g.y
    if dist is None:
        dist = g.dist(f)
    return r@r+p.factor*factors(g,a)+p.l1*np.abs(f).sum()+p.fusion*g.fusion_norm(dist), dist


def step_factors(g, a, f, p, rate=1.):
    path = os.environ.get('MTPL_FACTOR_LIB')
    if path:
        from fast_factor import block
        return block(path, g, a, f, p, rate=rate)
    u = combine(g,f)
    if g.method == 'MMTPL':
        z = g.x*u
        # A single step per feature preserves the l2,1 proximal map.
        den = np.max(g.R.T@(np.abs(z)*np.abs(z).sum(axis=1,keepdims=True)),axis=0)
        eta = (.5*rate)/np.maximum(den,1e-12)
        for _ in range(p.inner):
            r = dot(z,a[g.task])-g.y
            v = a-2*eta*(g.R.T@(r[:,None]*z))
            a = v*np.maximum(1-p.factor*eta/np.maximum(np.linalg.norm(v,axis=0),1e-15),0)
    else:
        # Frobenius upper bound for each task's row-wise tensor design.
        den = np.add.reduceat(dot(g.x,g.x)*dot(u,u),g.start)+p.factor
        eta = (.5*rate)/np.maximum(den,1e-12)
        for _ in range(p.inner):
            r = dot(design(g,a),u)-g.y
            common = a.sum(axis=0)/(g.T+1)
            tmp = u*r[:,None]
            if g.equal:
                xt = g.x.reshape(g.T,-1,g.d).transpose(0,2,1)
                grad = xt@tmp.reshape(g.T,-1,u.shape[1])
            else:
                grad = np.stack([x.T@v for x,v in zip(g.xs,np.split(tmp,g.start[1:]))])
            a = a-2*eta[:,None,None]*(grad+p.factor*(a-common))
    return a


def parameters(g, a, f):
    """Return sample-specific coefficients including their task-wide term."""
    u = combine(g,f)
    if g.method == 'MMTPL':
        return u*a[g.task]
    if g.equal:
        return (u.reshape(g.T,-1,u.shape[1])@a.transpose(0,2,1)).reshape(g.n,g.d)
    return np.vstack([h@b.T for h,b in zip(np.split(u,g.start[1:]),a)])


def fit(g,p,part='full',retry=True,initial_slopes=None,*,initial_pair=None,rate=1.,
        warm_steps=0,warm_fraction=.1,diagnostics=None,keep_distances=False,
        keep_factors=False,local_fraction=1.):
    """Return sample parameters and the accepted target-objective trajectory.

    Optional continuation moves precede the full-penalty solve. Retain the
    earliest best warm iterate under the target penalties, including step 0.
    The inner trajectory under changing penalties is never used for stopping
    the target solve. With keep_distances=True and a diagnostics dict,
    return the accepted final edge distances in diagnostics['edge_distances'].
    keep_factors retains the accepted pair in diagnostics['pair'].
    local_fraction damps the local coefficient proposal before the factor
    update. The true objective still determines acceptance and stopping.
    """
    if (not isinstance(warm_steps,(int,np.integer)) or warm_steps<0
            or not 0 < warm_fraction <= 1):
        raise ValueError('Invalid warm-up schedule')
    if part not in ('full','global','local'):
        raise ValueError(part)
    if not (0 < rate <= 1 and 0 < local_fraction <= 1):
        raise ValueError('Use a step fraction in (0, 1]')
    if initial_pair is None:
        a,f = start(g,p,initial_slopes)
    else:
        if initial_slopes is not None:
            raise ValueError('Supply just one initialization')
        a,f = map(np.asarray, initial_pair)
        expected = (g.T,g.d) if g.method == 'MMTPL' else (g.T,g.d,p.rank)
        if (a.shape != expected or f.shape != (g.n+g.T,expected[-1])
                or not _finite(a) or not _finite(f)):
            raise ValueError('Bad initial factor pair')
        a, f = a.astype(float), f.astype(float)
    freeze = slice(0,0)
    if part == 'global':
        freeze = slice(g.T,None)
    if part == 'local':
        f[g.T:] += f[g.task]
        freeze = slice(0,g.T)
    f[freeze] = 0
    g = g._restricted(part)
    value, dist = objective(g,a,f,p)
    if not np.isfinite(value):
        raise FloatingPointError('Non-finite initial objective')
    hist = [value]
    best = 0
    if warm_steps:
        a0,f0,dd = a,f,dist
        for i in range(warm_steps):
            frac = warm_fraction**(1-i/warm_steps)
            q = replace(p, factor=p.factor*frac, fusion=p.fusion*frac, l1=p.l1*frac,
                        outer=1)
            initial = objective(g,a0,f0,q,dist=dd)
            a0,f0,_,dd = _solve(g,q,a0,f0,freeze,initial,retry,rate,local_fraction)
            candidate,_ = objective(g,a0,f0,p,dist=dd)
            if np.isfinite(candidate) and candidate < hist[-1]:
                hist.append(candidate)
                a,f,dist,best = a0,f0,dd,i+1
    a,f,main,final_dist = _solve(g,p,a,f,freeze,(hist[-1],dist),retry,rate,local_fraction)
    if diagnostics is not None:
        if keep_factors:
            diagnostics['pair'] = a, f
        if keep_distances:
            diagnostics['edge_distances'] = final_dist
        diagnostics.update(warm_best_step=best, warm_objective=hist[-1],
                           target_steps=len(main)-1, factor_nnz=np.count_nonzero(a),
                           factor_size=a.size, local_nnz=np.count_nonzero(f[g.T:]),
                           local_size=f[g.T:].size)
    return parameters(g,a,f), np.asarray(hist+main[1:])


def _solve(g,p,a,f,freeze,initial,retry,rate,local_fraction):
    value,dist = initial
    hist = [value]
    for outer in range(p.outer):
        z = design(g,a)
        L,degree = g.laplacian(dist,p.fusion,p.smooth/(outer+1))
        path = os.environ.get('MTPL_PROX_LIB')
        if path and g.stream is not None:
            from proximal import update
            v = update(path, g, z, f, L, degree, p, rate, freeze)
        else:
            den = 4*np.abs(z)*np.abs(z).sum(axis=1,keepdims=True)
            eta = rate/np.maximum(np.vstack([g.R.T@den,den])+2*degree[:,None],1e-12)
            v = f
            for _ in range(p.inner):
                r = dot(z,combine(g,v))-g.y
                grad = 2*r[:,None]*z
                b = v-eta*(np.vstack([g.R.T@grad,grad])+L@v)
                v = np.sign(b)*np.maximum(np.abs(b)-p.l1*eta,0)
                v[freeze] = 0
        if local_fraction < 1 and v is not f:
            v[g.T:] = f[g.T:] + local_fraction*(v[g.T:]-f[g.T:])
        new = step_factors(g,a,v,p,rate)
        candidate, new_dist = objective(g,new,v,p)
        if not np.isfinite(candidate):
            raise FloatingPointError('Non-finite objective')
        # An exactly fused cluster can reject the smoothed coefficient
        # proposal. Still minimize over factors at the old coefficients.
        if retry and candidate>hist[-1]:
            v = f
            new = step_factors(g,a,v,p,rate)
            candidate, new_dist = objective(g,new,v,p,dist=dist)
        if not np.isfinite(candidate) or candidate > hist[-1]:
            break
        a,f,dist = new,v,new_dist
        hist.append(candidate)
        tolerance = 1e-5 if g.method=='MTPL' else 1e-3
        if hist[-2]-candidate <= tolerance*hist[-2]:
            break
    return a,f,hist,dist


def queries(g, test):
    """Build neighbor data from one query design per training task."""
    test = list(map(np.asarray, test))
    # Neighbor lookup may use projected features in g.xs, independently
    # of the coefficient width used for prediction.
    if len(test) != len(g.xs) or any(z.ndim != 2 or not len(z) or z.shape[1] != x.shape[1]
                                    for x, z in zip(g.xs, test)):
        raise ValueError('Expected one nonempty query design of matching width per task')
    xq = np.vstack(test)
    if not _finite(xq):
        raise ValueError('Query designs must contain finite real values')
    grouped = _grouped(g.xs, test)
    if grouped is not None:
        return (xq, *grouped)
    out = []
    for t, (x, q) in enumerate(zip(g.xs,test)):
        if t==0 or x is not g.xs[t-1] or q is not test[t-1]:
            i,j,dist = neighbors(x,q)
        out.append((i,j+g.start[t],np.exp(-.01*dist)))
    i,j,w = [np.concatenate(v) for v in zip(*[
        (r+s,c,w) for (r,c,w),s in zip(out,np.cumsum([0]+list(map(len,test))[:-1]))])]
    return xq,i,j,w


def _prediction_inputs(theta, q):
    """Validate grouped query edges before indexing or dispatching to C++."""
    theta = np.asarray(theta)
    x, i, j, w = map(np.asarray, q)
    if (theta.ndim != 2 or x.ndim != 2 or not theta.size or not x.size
            or theta.shape[1] != x.shape[1] or not _finite(theta) or not _finite(x)):
        raise ValueError('Expected finite real coefficients and queries of matching width')
    if (i.ndim != 1 or i.size == 0 or i.shape != j.shape or i.shape != w.shape
            or i.dtype.kind not in 'iu' or j.dtype.kind not in 'iu'
            or j.min() < 0 or j.max() >= len(theta) or not _finite(w) or np.any(w <= 0)):
        raise ValueError('Invalid neighbors')
    # Validate group order and coverage while building both solvers' offsets.
    boundary = np.flatnonzero(i[1:] != i[:-1])+1
    if len(boundary)+1 != len(x) or i[0] != 0 or not np.array_equal(i[boundary], np.arange(1, len(x))):
        raise ValueError('Missing or unordered query')
    ptr = np.empty(len(x)+1, dtype=np.int64)
    ptr[0], ptr[1:-1], ptr[-1] = 0, boundary, len(i)
    return theta, x, i, j, w.astype(float, copy=False), ptr


def predict(theta, q):
    """Batched modified Weiszfeld update, stopping each query independently."""
    theta, x, i, j, w, ptr = _prediction_inputs(theta, q)
    obs = theta[j]
    def total(a):
        return np.add.reduceat(a,ptr[:-1],axis=0)
    z = total(obs*w[:,None])/total(w)[:,None]
    done = np.zeros(len(x), dtype=bool)
    for _ in range(60):
        delta = obs-z[i]
        d = norm(delta)
        weights = np.divide(w,d,out=np.zeros_like(w),where=d>1e-12)
        force = total(weights[:,None]*delta)
        pull, hit, denom = norm(force), total(w*(d<=1e-12)), total(weights)
        done |= (pull <= hit) | (denom == 0)
        step = np.zeros_like(pull)
        live = ~done
        step[live] = (1-hit[live]/pull[live])/denom[live]
        z += force*step[:, None]
        done |= pull*step < 1e-10
        if done.all():
            break
    return dot(x,z)


def metrics(y, pred):
    pred = np.asarray(pred)
    n = np.array(list(map(len,y)))
    if not n.size or np.any(n == 0):
        raise ValueError('Expected a nonempty response vector per task')
    starts = np.r_[0,n.cumsum()[:-1]]
    target = np.concatenate(y)
    if target.ndim != 1 or pred.shape != target.shape or not _finite(target) or not _finite(pred):
        raise ValueError('Expected finite, aligned target and prediction vectors')
    e = np.subtract(target, pred, dtype=np.result_type(target, pred, float))
    mse = np.add.reduceat(e*e,starts)/n
    # Batch the many short rating tasks, keeping NumPy's two-pass variance.
    # Preserve each original dtype for heterogeneous input.
    if (n[0] > 1 and np.all(n == n[0]) and target.ndim == 1
            and target.dtype == np.float64
            and all(type(v) is np.ndarray and v.dtype == target.dtype
                    and v.flags.c_contiguous for v in y)):
        var = target.reshape(len(n), -1).var(axis=1, ddof=1)
    else:
        var = np.array([np.var(v, ddof=1) if len(v)>1 else 0 for v in y])
    ok = var>1e-15
    return dict(rmse=np.average(np.sqrt(mse),weights=n),mae=np.abs(e).mean(),
                nmse=np.average(mse[ok]/var[ok],weights=n[ok]) if ok.any() else np.nan,
                undefined=int((~ok).sum()))


@lru_cache(maxsize=4)
def _weber(path):
    import ctypes as ct
    lib = ct.CDLL(path)
    double = np.ctypeslib.ndpointer(np.float64, flags='C_CONTIGUOUS')
    integer = np.ctypeslib.ndpointer(np.int64, flags='C_CONTIGUOUS')
    lib.weber.restype = None
    lib.weber.argtypes = [ct.c_int64,ct.c_int64,double,double,integer,integer,double,double]
    return lib.weber


def native_predict(theta, q):
    """Optional shared library, enabled explicitly via MTPL_WEBER_LIB."""
    if not os.environ.get('MTPL_WEBER_LIB'):
        return predict(theta,q)
    theta, x, _, j, w, ptr = _prediction_inputs(theta, q)
    kernel = _weber(os.environ['MTPL_WEBER_LIB'])
    out = np.empty(len(x))
    arr = np.ascontiguousarray
    kernel(len(x),x.shape[1],arr(theta,float),arr(x,float),arr(ptr,np.int64),
           arr(j,np.int64),arr(w,float),out)
    return out
