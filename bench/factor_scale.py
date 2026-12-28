"""Optional post-fit reparameterization for the batched MTPL and MMTPL solvers."""
import numpy as np

from fast_models import combine, objective, parameters


def restrict(g, pair, part):
    """Apply a restriction before adjusting the representation."""
    a, b = (np.array(block, dtype=float, copy=True) for block in pair)
    if part == 'local':
        b[g.T:] = combine(g, b)
        b[:g.T] = 0.
    elif part == 'global':
        b[g.T:] = 0.
    elif part != 'full':
        raise ValueError('Unknown model restriction')
    return a, b


def _median(x):
    """Minimum absolute shift among all minimizing medians along the row axis."""
    left, right = (x.shape[-2]-1)//2, x.shape[-2]//2
    order = np.partition(x, (left, right), axis=-2)
    return np.clip(0., order[..., left, :], order[..., right, :])


def shift(g, b):
    """Minimize loading L1 over translations preserving the graph differences."""
    z = b.copy()
    z[:g.T] *= -1.
    if g.method == 'MMTPL':
        offset = _median(z)
    elif g.equal:
        blocks = z[g.T:].reshape(g.T, -1, z.shape[1])
        offset = _median(np.concatenate((z[:g.T, None], blocks), axis=1))
    else:
        blocks = np.split(z[g.T:], g.start[1:])
        offset = np.stack([_median(np.vstack((v, block)))
                           for v, block in zip(z[:g.T], blocks, strict=True)])
    out = b.copy()
    out[:g.T] += offset
    out[g.T:] -= offset if g.method == 'MMTPL' else offset[g.task]
    return out


def penalties(g, a, b, p):
    """Return factor cost, L1 cost and tangential fusion weights by column."""
    if g.p != 1:
        raise ValueError('This majorizer requires p = 1')
    if g.method == 'MMTPL':
        u = p.factor*np.linalg.norm(a, axis=0)
    else:
        shared = a.sum(axis=0)/(g.T+1)
        u = p.factor*((shared**2).sum(0)+((a-shared)**2).sum((0, 1)))
    v = p.l1*np.abs(b).sum(0)
    q = np.zeros(b.shape[1])
    for first in range(0, len(g.i), 16384):
        block = slice(first, first+16384)
        delta = b[g.i[block]]-b[g.j[block]]
        delta *= delta
        norm = np.sqrt(delta.sum(axis=1))
        weight = np.divide(p.fusion*g.w[block], norm, out=np.zeros_like(norm), where=norm>0)
        q += weight@delta
    return u, v, q


def scales(u, v, q, power):
    """Solve power*u*c**(power+2) = v*c + q for each positive cost pair."""
    if power not in (1, 2):
        raise ValueError('Expected a linear or quadratic factor cost')
    costs = np.asarray([u, v, q], dtype=float)
    if costs.ndim != 2 or not np.isfinite(costs).all() or np.any(costs < 0):
        raise ValueError('Invalid column costs')
    u, v, q = costs
    active = (u > 0) & ((v > 0) | (q > 0))
    a, b, d = power*u[active], v[active], q[active]
    hi = np.maximum((2*b/a)**(1/(power+1)), (2*d/a)**(1/(power+2)))
    lo = hi/2
    for _ in range(45):
        mid = (lo+hi)*.5
        small = a*mid**(power+2) < b*mid+d
        lo, hi = np.where(small, mid, lo), np.where(small, hi, mid)
    c = np.ones_like(u)
    c[active] = .5*(lo+hi)
    return c


def equilibrate(g, p, pair, part='full', *, center=True):
    """Try one shift and scale step, guarding the objective and predictions.

    The input should already obey the selected restriction. Checks compare
    to that feasible pair. Applying 'global' to a full model would discard
    its local predictions, so a nonzero local block is rejected here.
    """
    if g.p != 1 or g.method not in ('MTPL', 'MMTPL'):
        raise ValueError('Only MTPL and MMTPL at p = 1 are supported')
    reg = np.array([p.factor, p.fusion, p.l1])
    if not np.isfinite(reg).all() or np.any(reg < 0):
        raise ValueError('Expected nonnegative finite penalties')
    a, b = (np.asarray(block, dtype=float) for block in pair)
    expected = (g.T, g.d) if g.method == 'MMTPL' else (g.T, g.d, p.rank)
    if (a.shape != expected or b.shape != (g.T+g.n, expected[-1]) or
            not np.isfinite(a).all() or not np.isfinite(b).all()):
        raise ValueError('Invalid factor pair')
    if part == 'global' and b[g.T:].any():
        raise ValueError('Apply the global restriction before post-processing')
    if part == 'local' and b[:g.T].any():
        raise ValueError('Apply the local restriction before post-processing')
    a, b = restrict(g, (a, b), part)
    previous = objective(g, a, b, p)[0]
    if not np.isfinite(previous):
        raise FloatingPointError('Initial objective is not finite')
    z = shift(g, b) if center and part == 'full' else b
    with np.errstate(over='raise', divide='raise', invalid='raise'):
        u, v, q = penalties(g, a, z, p)
        c = scales(u, v, q, 1 if g.method == 'MMTPL' else 2)
        candidate = a*c, z/c
    current = objective(g, *candidate, p)[0]
    if not np.isfinite(current) or current > previous:
        return a, b
    if not np.allclose(parameters(g, *candidate), parameters(g, a, b),
                       rtol=1e-10, atol=1e-11):
        return a, b
    return candidate
