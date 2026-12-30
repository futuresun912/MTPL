"""Batched single-task MMTPL controls for the small Computer designs.

Keep every reduction within a task. In particular a one-task L2,1
penalty on the feature factor reduces to its entrywise L1 norm.
"""
import numpy as np
from scipy.spatial.distance import cdist


def _graph(x):
    """Dense within-task adjacency for short tasks, keeping fifth-place ties."""
    t, n, _ = x.shape
    dist = np.empty((t, n, n))
    for block, dst in zip(x, dist):
        cdist(block, block, 'sqeuclidean', out=dst)
    row = np.arange(n)
    dist[:, row, row] = np.inf
    k = min(n-1, 5)-1
    cutoff = np.partition(dist, k, axis=2)[:, :, k:k+1]
    w = np.where(dist <= cutoff*(1+2e-14), np.exp(-.01*np.sqrt(dist)), 0.)
    return w+w.transpose(0, 2, 1)


def _factors(x, y, a, f, p):
    z = x*f
    den = (np.abs(z)*np.abs(z).sum(axis=2, keepdims=True)).sum(axis=1)
    eta = .25/np.maximum(den, 1e-12)
    for _ in range(p.inner):
        r = np.einsum('tnd,td->tn', z, a)-y
        v = a-2*eta*np.einsum('tn,tnd->td', r, z)
        a = v*np.maximum(1-p.factor*eta/np.maximum(np.abs(v), 1e-15), 0.)
    return a


def _loadings(x, y, a, f, w, dist, p, outer):
    lap = -p.fusion*w/np.hypot(dist, p.smooth/(outer+1))
    degree = -lap.sum(axis=2)
    idx = np.arange(x.shape[1])
    lap[:, idx, idx] = degree
    z = x*a[:, None, :]
    den = 4*np.abs(z)*np.abs(z).sum(axis=2, keepdims=True)
    eta = .5/np.maximum(den+2*degree[:, :, None], 1e-12)
    for _ in range(p.inner):
        r = np.einsum('tnd,tnd->tn', z, f)-y
        v = f-eta*(2*r[:, :, None]*z+lap@f)
        f = np.sign(v)*np.maximum(np.abs(v)-p.l1*eta, 0.)
    return f


def _objective(x, y, a, f, w, p, dist=None):
    if dist is None:
        # Direct differences avoid cancellation at nearly fused vertices.
        delta = f[:, :, None, :]-f[:, None, :, :]
        dist = np.sqrt(np.einsum('tijd,tijd->tij', delta, delta))
    r = np.einsum('tnd,tnd->tn', x*a[:, None, :], f)-y
    value = ((r*r).sum(axis=1)+p.factor*np.abs(a).sum(axis=1)
             +p.l1*np.abs(f).sum(axis=(1, 2))
             +.5*p.fusion*np.einsum('tij,tij->t', w, dist))
    if not np.isfinite(value).all():
        raise FloatingPointError('Non-finite isolated objective')
    return value, dist


def batch(xs, ys, p):
    """Stack independent single-task fits in task order, with equal sizes.

    Equivalent to fitting Graph([x], [y], 'MMTPL') with part='local',
    power 1, rate .5 and the unpooled ridge start for each task separately.
    Supply already centered responses and a design ending in the intercept.
    """
    if p.share != 0:
        raise ValueError('Use the unpooled ridge start (share=0)')
    x, y = np.asarray(xs), np.asarray(ys)
    if (x.ndim != 3 or not len(x) or not 2 <= x.shape[1] <= 30 or not x.shape[2]
            or y.shape != x.shape[:2] or x.dtype.kind not in 'fiu'
            or y.dtype.kind not in 'fiu' or not np.isfinite(x).all()
            or not np.isfinite(y).all() or not np.all(x[:, :, -1] == 1)):
        raise ValueError('Expected aligned finite short tasks with an intercept')
    x, y = x.astype(float, copy=False), y.astype(float, copy=False)
    t, n, d = x.shape
    w = _graph(x)
    reg = p.ridge*np.eye(d)
    reg[-1, -1] *= .01
    xt = x.transpose(0, 2, 1)
    gram = xt@x+reg
    slopes = np.linalg.solve(gram, xt@y[:, :, None])[:, :, 0]
    a = np.sign(slopes)*np.sqrt(np.abs(slopes)+.01)
    a[a == 0] = .1
    f = np.zeros_like(x)
    residual = y-np.einsum('tnd,td->tn', x, slopes)
    f[:, :, -1] = p.local*residual/a[:, -1, None]
    f += (slopes/a)[:, None, :]
    value, dist = _objective(x, y, a, f, w, p)
    live = np.ones(t, bool)
    for outer in range(p.outer):
        v = _loadings(x, y, a, f, w, dist, p, outer)
        b = _factors(x, y, a, v, p)
        trial, edges = _objective(x, y, b, v, w, p)
        retry = live & (trial > value)
        if retry.any():
            v[retry] = f[retry]
            args = x[retry], y[retry]
            b[retry] = _factors(*args, a[retry], v[retry], p)
            trial[retry], edges[retry] = _objective(
                *args, b[retry], v[retry], w[retry], p, dist[retry])
        accepted = live & (trial <= value)
        a[accepted], f[accepted] = b[accepted], v[accepted]
        live = accepted & (value-trial > 1e-3*value)
        if not live.any():
            break
        value[live], dist[live] = trial[live], edges[live]
    return (a[:, None, :]*f).reshape(t*n, d)
