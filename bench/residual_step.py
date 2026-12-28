"""MMTPL residual directions and a safeguarded joint refinement. See RESIDUAL.md."""
from dataclasses import replace

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.spatial.distance import cdist

from balance_check import balance
from fast_models import dot, fit, objective, parameters
from slope_search import distinct_profiles, profiles

LABELS = ('start', 'proposal', 'global', 'local', 'full', 'plain', 'uncentered', 'local_shift')
REDUCTION = 256.


def grid(name):
    """Keep the fourteen distinct global pilot settings in the comparison."""
    if name == 'Computer':
        for i, p in enumerate(distinct_profiles()):
            yield replace(p, plan=replace(p.plan, residual=(.875, .75, 1., .875)[i//4]),
                          slope=1., fraction=.25)
    elif name == 'Parkinsons':
        for p in profiles(name):
            yield replace(p, slope=1., fraction=.25)
    else:
        raise ValueError(name)


def designs(g, cache):
    """Cache unique training designs and local ridge operators within a fold."""
    if 'designs' not in cache:
        z, idx, n = np.unique(g.x, axis=0, return_inverse=True, return_counts=True)
        dist = cdist(z, z, 'sqeuclidean')
        k = min(11, len(z)-1)
        # Include each center, up to eleven other designs and boundary ties.
        mask = (dist <= np.partition(dist, k, axis=1)[:, k, None]).astype(float)
        gram = z.T @ (z[None, :, :]*mask[:, :, None])
        weights = np.linalg.solve(gram+.01*np.eye(g.d), z.T[None, :, :]*mask[:, None, :])
        cache['designs'] = z, idx.ravel(), n, weights
    return cache['designs']


def pooled_field(g, r, factors, cache):
    """Project repeated-design residuals off the task model, then fit local slopes."""
    z, idx, n, weights = designs(g, cache)
    means = np.bincount(idx, weights=r)/n
    contrast = means-z@np.linalg.lstsq(z, means, rcond=None)[0]
    return (weights@contrast)[idx]*factors/(factors**2+.001)


def smoother(x):
    """Factor the Gaussian smoother once per training task, including its LOO diagonal."""
    width = (x.shape[1]-1)/2
    k = np.exp(-cdist(x, x, 'sqeuclidean')/(2*width))
    chol = cho_factor(k+.5*np.eye(len(k)))
    diagonal = cho_solve(chol, np.eye(len(k))).diagonal().copy()
    return width, k, chol, diagonal


def voice_direction(g, r, factors, cache, base):
    """Use deleted residual predictions to damp each subject's local direction."""
    if 'kernels' not in cache:
        cache['kernels'] = [smoother(x) for x in g.xs]
    # Keep each task solve and matrix product in its original order.
    # Batch only the elementwise damping and bias calibration across rows.
    grad, fitted = np.empty(g.x.shape), np.empty(g.n)
    gains = np.empty(g.T)
    for t, (x, start, system) in enumerate(zip(g.xs, g.start, cache['kernels'], strict=True)):
        width, k, chol, diagonal = system
        rows = slice(start, start+len(x))
        v = r[rows]
        alpha = cho_solve(chol, v)
        y = k@alpha
        fitted[rows] = y
        # LOO for the residual smoother conditional on the supplied residuals.
        deleted = v-alpha/diagonal
        gains[t] = (deleted@v)/(deleted@deleted+1e-6)
        grad[rows] = (k@(x*alpha[:, None])-x*y[:, None])/width
    h = factors
    field = grad*h/(h*h+.005)
    offset = fitted-dot(g.x[:, :-1], field[:, :-1]*h[:, :-1])
    field[:, -1] = np.divide(offset, h[:, -1], out=np.zeros_like(r), where=abs(h[:, -1]) > 1e-10)
    return field, .5*(base+np.clip(gains, 0., 1.))


def fold(g, b):
    """Express the same predictor entirely through local rows."""
    out = b.copy()
    out[g.T:] += out[g.task]
    out[:g.T] = 0.
    return out


def accept(g, cfg, a, b, delta):
    """Backtrack against the original unsmoothed criterion, including fusion."""
    old = objective(g, a, b, cfg)[0]
    for fraction in (1., .5, .25, .125):
        candidate = b+fraction*delta
        new = objective(g, a, candidate, cfg)[0]
        if np.isfinite(new) and new < old:
            return candidate, fraction, old, new
    return b, 0., old, old


def intercept(g, u, prediction):
    mean = (g.R.T@(g.y-dot(g.x, prediction)))/np.bincount(g.task)
    return np.divide(mean, u[:, -1], out=np.zeros_like(mean), where=abs(u[:, -1]) > 1e-10)


def pilot_fit(study, p):
    """Fit the common linear pilot once. Return its residuals and target config."""
    g, plan = study.g, p.plan
    rating = study.name == 'Computer'
    if g.method != 'MMTPL' or g.p != 1 or not np.all(g.x[:, -1] == 1.):
        raise ValueError('Expected unit-power MMTPL with an intercept')
    # A task-only pilot, with no local shifts or slopes at entry.
    pair = study.initialize(replace(plan, residual=0.))
    a0, b0 = pair
    if np.any(b0[g.T:]):
        raise ValueError('Expected a linear start')
    start = parameters(g, a0, b0)
    if rating:
        a0[:, -1] /= 32.
        b0[:, -1] *= 32.
    pilot = plan.params()
    pair, _ = balance(g, pilot, (a0, b0), 'global')
    info = {}
    theta, hist = fit(g, pilot, 'global', initial_pair=pair, rate=plan.rate,
                      diagnostics=info, keep_factors=True)
    if not np.isfinite(hist).all() or np.any(np.diff(hist) > 0):
        raise ArithmeticError('Nonmonotone pilot')
    a, b = info['pair']
    # A separate, weaker penalty regime admits new edges from an exactly
    # fused start. Never compare a pilot loss to a target loss.
    cfg = replace(pilot, outer=2, factor=pilot.factor/REDUCTION,
                  fusion=pilot.fusion/REDUCTION, l1=pilot.l1/REDUCTION)
    return start, a, b, g.y-dot(g.x, theta), cfg


def train(study, p, cache, *, adaptive=True, capture=None, parts=('full', 'local', 'global', 'plain')):
    """Optionally retain pilot and refinement states for paired experiments."""
    start, a, b, residual, cfg = pilot_fit(study, p)
    g, plan = study.g, p.plan
    rating = study.name == 'Computer'
    empty = dict(initial='', proposal='', fitted='', final='', steps='', fraction_used='',
                 gain_mean='', gain_sd='', centered='', local_rms='')
    models = {'start': (start, empty)}
    if rating:
        field = pooled_field(g, residual, a[g.task], cache)
        gain = np.full(g.T, plan.residual)
    else:
        field, gain = voice_direction(g, residual, a[g.task], cache, plan.residual)
        if not adaptive:
            gain = np.full(g.T, plan.residual)
    rate = .25 if rating else .0625
    delta = np.zeros_like(b)
    delta[g.T:] = field*gain[g.task, None]
    moved, fraction, old, new = accept(g, cfg, a, b, delta)

    if capture is not None:
        capture.update(a=a, b=b, residual=residual, cfg=cfg)

    def add(label, u, v, first, proposed, fitted, last, steps, fraction, center=0.):
        losses = [first, proposed, fitted, last]
        if not np.isfinite(losses).all() or np.any(np.diff(losses) > 0):
            raise ArithmeticError('Nonmonotone target phase')
        if (label == 'global' and v[g.T:].any()) or (label.startswith('local') and v[:g.T].any()):
            raise ArithmeticError('Frozen coefficient changed')
        rms = np.sqrt(np.sum((v[g.T:]*u[g.task])**2)/g.n)
        models[label] = parameters(g, u, v), dict(
            initial=first, proposal=proposed, fitted=fitted, final=last, steps=steps,
            fraction_used=fraction, gain_mean=gain.mean(), gain_sd=gain.std(),
            centered=center, local_rms=rms)
        if capture is not None:
            capture[label] = u, v

    add('proposal', a, moved, old, new, new, new, 0, fraction)

    for part in parts:
        first, proposed, v, scale = old, new, moved, fraction
        if part == 'local':
            v, scale, first, proposed = accept(g, cfg, a, fold(g, b), delta)
        elif part in ('global', 'plain'):
            proposed, v, scale = old, b, 0.
        info = {}
        arm = 'full' if part == 'plain' else part
        prediction, h = fit(g, cfg, arm, initial_pair=(a, v), rate=rate,
                            local_fraction=p.fraction, diagnostics=info, keep_factors=True)
        if h[0] != proposed or not np.isfinite(h).all() or np.any(np.diff(h) > 0):
            raise ArithmeticError('Invalid refinement history')
        u, v = info['pair']
        steps = len(h)-1
        if part in ('full', 'local'):
            label = 'uncentered' if part == 'full' else 'local'
            add(label, u, v, first, proposed, h[-1], h[-1], steps, scale)
        # A task-wide intercept correction. Also allow the local-only
        # control the same shift, represented as equal changes per task.
        offset = intercept(g, u, prediction)
        change = np.zeros_like(v)
        if part == 'local':
            change[g.T:, -1] = offset[g.task]
        else:
            change[:g.T, -1] = offset
        corrected, step, before, after = accept(g, cfg, u, v, change)
        if before != h[-1]:
            raise ArithmeticError('Inconsistent refinement objective')
        add('local_shift' if part == 'local' else part, u, corrected, first, proposed,
            before, after, steps, scale, step)
    return models
