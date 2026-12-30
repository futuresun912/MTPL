"""Training-only warm starts in the original factor dimensions."""
import numpy as np
from scipy.linalg import eigh, cho_factor, cho_solve
from scipy.spatial.distance import cdist
from fast_models import dot


def posterior(xs, ys, iterations=24, pooled_noise=20.):
    """Gaussian task coefficients with pooled or partially pooled noise.

    The last (constant) design column contains the intercept. Posterior
    covariances enter both M steps. The noise update adds pooled_noise
    pseudo-observations per task with a common residual variance.
    """
    d = xs[0].shape[1]
    n = np.array(list(map(len, ys)))
    gram = np.stack([x.T @ x for x in xs])
    cross = np.stack([x.T @ y for x, y in zip(xs, ys)])
    yy = np.array([y @ y for y in ys])
    eye = np.eye(d)
    mu = np.linalg.solve(gram.sum(0) + .001*eye, cross.sum(0))
    sigma = max(1e-8, (yy.sum()-2*mu@cross.sum(0)+mu@gram.sum(0)@mu)/n.sum())
    noise = np.full(len(n), sigma)
    cov = eye*sigma/d
    for _ in range(iterations):
        precision = np.linalg.inv(cov + 1e-8*eye)
        c = np.linalg.inv(precision + gram/noise[:, None, None])
        w = np.einsum('tij,tj->ti', c, cross/noise[:, None] + precision@mu)
        mu = w.mean(0)
        cov = c.mean(0) + (w-mu).T@(w-mu)/len(n)
        err = yy - 2*dot(w,cross) + np.einsum('tij,ti,tj->t',gram,w,w)
        err = np.maximum(err + np.einsum('tij,tji->t',gram,c), 0.)
        pooled = err.sum()/n.sum()
        if np.isinf(pooled_noise):
            noise.fill(max(pooled, 1e-8))
        else:
            noise = np.maximum((err + pooled_noise*pooled)/(n+pooled_noise), 1e-8)
    return w


def speech_metric(xs, ys, strength=.2):
    """Optional supervised *linear* metric on training PCs for letter codes.

    Keep the original dimension. A ridge on within-class scatter stabilizes
    the generalized eigenvectors. Never pass query labels to this routine.
    """
    x = np.vstack(xs)[:, :-1]
    _, idx, count = np.unique(np.concatenate(ys), return_inverse=True, return_counts=True)
    sums = np.zeros((len(count), x.shape[1]))
    np.add.at(sums, idx, x)
    within = x-(sums/count[:, None])[idx]
    within = within.T@within/len(x)
    x = x-x.mean(0)
    between = x.T@x/len(x)-within
    lo = max(1e-8, np.trace(within)/len(within))
    values, vectors = eigh(between, within + strength*lo*np.eye(len(within)))
    m = vectors * np.sqrt(.02+np.maximum(values, 0))
    return m/max(1e-8, np.std(x@m))


class TangentDistances:
    """Bounded squared-distance cache for one training fold, keyed by task."""

    def __init__(self, limit):
        if not isinstance(limit, (int, np.integer)) or limit < 0:
            raise ValueError('Use a nonnegative distance cache size')
        self._limit = int(limit)
        self._entries = {}
        self.size = 0

    def kernel(self, task, z, gamma):
        entry = self._entries.get(task)
        if entry is not None:
            old, dist = entry
            if old.dtype == z.dtype and np.array_equal(old, z):
                return _kernel(dist, gamma, True)
            self.size -= old.nbytes + dist.nbytes
            del self._entries[task]
        dist = cdist(z, z, 'sqeuclidean')
        size = z.nbytes + dist.nbytes
        keep = self.size + size <= self._limit
        if keep:
            self._entries[task] = (z.copy(), dist)
            self.size += size
        return _kernel(dist, gamma, keep)


def _kernel(dist, gamma, keep=False):
    kernel = np.multiply(dist, -gamma, out=np.empty_like(dist) if keep else dist)
    return np.exp(kernel, out=kernel)


def tangent_start(g, p, width, reg, *, distances=None):
    """Project training residual slopes onto K-2 directions per MTPL task.

    Differentiate a ridge-regularized RBF fit *at training rows only*.
    Reserve a column for the global linear fit and one for the intercept.
    The optimizer and the Weber predictor see only d-dimensional weights.
    Returns the factor pair and an independent initializer evaluator.
    """
    if g.method == 'MTPL' and p.rank < 3:
        raise ValueError('The tangent start requires rank >= 3')
    if reg <= 0 or width <= 0:
        raise ValueError('Positive kernel regularization and width required')
    fits = []
    if g.method == 'MTPL':
        a = np.zeros((g.T,g.d,p.rank))
        f = np.zeros((g.T+g.n,p.rank))
    else:
        a = np.zeros((g.T,g.d))
        f = np.zeros((g.T+g.n,g.d))
    for t,(x,y) in enumerate(zip(g.xs,g.ys)):
        d = g.d-1
        z = x[:,:d]
        ridge = np.eye(g.d)*p.ridge
        ridge[-1,-1] *= .01
        base = np.linalg.solve(x.T@x+ridge,x.T@y)
        residual = y-x@base
        gamma = 1/(width*d)
        # Reuse one factorization when multiple torques share a design.
        if not t or x is not g.xs[t-1]:
            kernel = (_kernel(cdist(z,z,'sqeuclidean'), gamma) if distances is None
                      else distances.kernel(t, z, gamma))
            # The RBF matrix is symmetric. A contiguous copy followed by
            # a transpose view gives LAPACK Fortran storage without a shuffle.
            system = kernel.copy().T
            system.ravel(order='F')[::len(z)+1] += reg
            chol = cho_factor(system,lower=True,overwrite_a=True)
            # Validate the factor only once per design, not per response.
            np.asarray_chkfinite(chol[0])
        alpha = cho_solve(chol, np.asarray_chkfinite(residual), check_finite=False)
        smooth = kernel@alpha
        slopes = 2*gamma*(kernel@(alpha[:,None]*z)-smooth[:,None]*z)
        idx = slice(g.T+g.start[t],g.T+g.start[t]+len(x))
        if g.method == 'MTPL':
            basis = np.linalg.eigh(slopes.T@slopes)[1][:,-(p.rank-2):]
            local = slopes@basis
            a[t,:,0] = base
            a[t,:d,1:1+basis.shape[1]] = basis
            a[t,-1,-1] = 1
            f[t,0] = 1
            f[idx,1:1+basis.shape[1]] = local
            f[idx,-1] = smooth-dot(local,z@basis)
        else:
            a[t] = np.sqrt(np.abs(base)+.1)
            f[t] = base/a[t]
            f[idx,:d] = slopes/a[t,:d]
            f[idx,-1] = (smooth-dot(slopes,z))/a[t,-1]
        fits.append((z,base,gamma,alpha))

    def control(test):
        return np.concatenate([q@b+np.exp(-h*cdist(q[:,:-1],z,'sqeuclidean'))@v
                               for q,(z,b,h,v) in zip(test,fits)])
    return (a,f),control
