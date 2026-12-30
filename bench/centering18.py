"""Task and local loading decompositions at fixed sample coefficients."""
import numpy as np

from fast_models import combine, objective, parameters
from factor_scale import _median


def _margin(g, cfg, width):
    """Sufficient strict consensus margin for the complete MMTPL task graph."""
    if g.T == 1 or g.method == 'MTPL':
        return None
    task = g.i < g.T
    i, j = np.triu_indices(g.T, 1)
    if not (np.array_equal(i, g.i[task]) and np.array_equal(j, g.j[task])):
        raise ValueError('Expected the complete MMTPL task graph')
    w = g.w[task]
    if g.p == .5:
        if not np.array_equal(g.half_weights, np.sqrt(2*g.w)):
            raise ValueError('Inconsistent directed half-power weights')
        w = 2*w
    sizes = np.diff(np.r_[g.start, g.n])
    return float(cfg.fusion*w.min() - 2*cfg.l1*(1+sizes.max())*np.sqrt(width)/g.T)


def recenter(g, cfg, pair):
    """Return a checked factor pair and diagnostics. Use only on full models.

    Save each task-plus-local sum, minimize loading L1 under the indicated
    translation family, and guard the true objective. The MMTPL margin in
    centering18.md certifies conditional optimality when nonnegative.
    For a negative margin retain the better of the input and consensus.
    """
    a, b = (np.asarray(v, dtype=float) for v in pair)
    shape = (g.T, g.d) if g.method == 'MMTPL' else (g.T, g.d, cfg.rank)
    costs = np.asarray([cfg.factor, cfg.l1, cfg.fusion])
    if (g.method not in ('MTPL', 'MMTPL') or g.p not in (1., .5)
            or (g.method == 'MTPL' and g.p != 1.) or g._active is not None
            or a.shape != shape or b.shape != (g.n+g.T, shape[-1])
            or not np.isfinite(a).all() or not np.isfinite(b).all()
            or not np.isfinite(costs).all() or np.any(costs < 0)
            or not np.isfinite(g.w).all() or np.any(g.w < 0)):
        raise ValueError('Invalid full model, graph weights or penalties')

    # The native Graph uses sorted upper-triangular edges. A task-to-sample
    # link or cross-task sample link invalidates the translation argument.
    sample = g.i >= g.T
    if (np.any(g.j[~sample] >= g.T) or (g.method == 'MTPL' and not sample.all())
            or not np.array_equal(g.task[g.i[sample]-g.T], g.task[g.j[sample]-g.T])):
        raise ValueError('Unsupported mixed edges')
    margin = _margin(g, cfg, shape[-1])
    z = combine(g, b)
    out = np.zeros_like(b)
    if g.method == 'MMTPL':
        # Every global loading is penalized, so include T copies of zero.
        out[:g.T] = _median(np.vstack((out[:g.T], z)))
    elif g.equal:
        blocks = z.reshape(g.T, -1, z.shape[1])
        out[:g.T] = _median(np.concatenate((out[:g.T, None], blocks), axis=1))
    else:
        for t, block in enumerate(np.split(z, g.start[1:])):
            out[t] = _median(np.vstack((out[t], block)))
    out[g.T:] = z-out[g.task]
    before = objective(g, a, b, cfg)[0]
    if not np.isfinite(before):
        raise FloatingPointError('Nonfinite input loss')
    after = objective(g, a, out, cfg)[0]
    old = parameters(g, a, b)
    new = parameters(g, a, out)
    ok = bool(np.isfinite(after) and after <= before
              and np.allclose(z, combine(g, out), atol=1e-12, rtol=1e-11)
              and np.allclose(old, new, atol=1e-11, rtol=1e-10))
    stats = dict(margin=margin, accepted=ok, certified=ok and (margin is None or margin >= 0.),
                 before=float(before), after=float(after if ok else before),
                 drift=float(np.max(np.abs(old-new))) if ok else 0.)
    return (a.copy(), out if ok else b.copy()), stats
