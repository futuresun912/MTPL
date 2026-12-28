"""Task and local updates with matched one-level controls. See TRANSFER.md."""
import numpy as np
from scipy import sparse

from computer10 import rating_step
from fast_models import dot, fit, objective, parameters
from residual_step import accept, fold, intercept, pilot_fit, train

LABELS = ('v9', 'v9_local', 'v9_global', 'proposal', 'global', 'local', 'local_fold', 'full')
FIELDS = ('initial', 'proposal', 'final', 'steps', 'fraction_used', 'centered')


def record(g, pair, log):
    a, b = pair
    task = np.sqrt(np.sum((a*b[:g.T])**2)/g.T)
    local = np.sqrt(np.sum((a[g.task]*b[g.T:])**2)/g.n)
    return parameters(g, a, b), dict(**{k: log[k] for k in FIELDS},
                                     local_rms=local, task_rms=task)


def ratings(g, p, state, cache, labels=('full', 'global', 'local', 'local_fold')):
    a, b, cfg = state['a'], state['b'], state['cfg']
    shared, local = rating_step(g, a, state['residual'], cache)
    gain = 1.5*p.plan.residual/.875
    models = {}
    for label in labels:
        part = 'local' if label == 'local_fold' else label
        delta = np.zeros_like(b)
        if part != 'global':
            delta[g.T:] = local
        if label != 'local':
            delta[:g.T] = shared
        start = b
        if part == 'local':
            start, delta = fold(g, b), fold(g, delta)
        moved, fraction, first, new = accept(g, cfg, a, start, gain*delta)
        log = dict(initial=first, proposal=new, final=new, steps=0,
                   fraction_used=fraction, centered=0.)
        if label == 'full':
            models['proposal'] = record(g, (a, moved), log)
        info = {}
        pred, h = fit(g, cfg, part, initial_pair=(a, moved), rate=.25,
                      local_fraction=p.fraction, diagnostics=info, keep_factors=True)
        u, v = info['pair']
        delta = np.zeros_like(v)
        delta[:g.T, -1] = intercept(g, u, pred)
        if part == 'local':
            delta = fold(g, delta)
        last, step, before, after = accept(g, cfg, u, v, delta)
        if h[0] != new or h[-1] != before or not np.isfinite(h).all() or np.any(np.diff(h) > 0):
            raise ArithmeticError('Invalid target history')
        models[label] = record(g, (u, last), dict(log, final=after, steps=len(h)-1, centered=step))
    return models


def transport(g, theta, cache):
    """Project training neighbor interpolation discrepancies onto task slopes."""
    if 'transport' not in cache:
        rows = g.i >= g.T
        edges = sparse.csr_matrix((g.w[rows], (g.i[rows]-g.T, g.j[rows]-g.T)),
                                  shape=(g.n, g.n))
        adj = edges+edges.T
        mass = adj.sum(axis=1).A1
        if not np.all(mass > 0):
            raise ValueError('Training graph has an isolated row')
        adj = sparse.diags(1./mass)@adj
        n = np.bincount(g.task)
        gram = np.stack([x.T@x for x in g.xs])/n[:, None, None]+np.eye(g.d)
        cache['transport'] = adj, n, gram
    adj, n, gram = cache['transport']
    gap = dot(g.x, theta-adj@theta)
    rhs = (g.R.T@(g.x*gap[:, None]))/n[:, None]
    return 2.*np.linalg.solve(gram, rhs[..., None])[..., 0]


def joint_correction(g, cfg, u, v, delta, bound):
    """Accept refinement and compensation together against the pre-fit loss."""
    for step in (1., .5, .25, .125):
        candidate = v+step*delta
        loss = objective(g, u, candidate, cfg)[0]
        if np.isfinite(loss) and loss < bound:
            return candidate, step, loss
    return v, 0., objective(g, u, v, cfg)[0]


def voice(g, base, state, cache, *, full_only=False):
    models = {}
    arms = [('full', 'uncentered')]
    if not full_only:
        for label, old in (('proposal', 'proposal'), ('global', 'global'), ('local', 'local_shift')):
            models[label] = record(g, state[old], base[old][1])
        arms.append(('local_fold', 'local'))
    slope = transport(g, base['proposal'][0], cache)
    for label, old in arms:
        # A task-constant field cancels under row normalization. The local
        # arm therefore receives exactly the same task-level information.
        pred, log = base[old]
        u, v = state[old]
        delta = np.zeros_like(v)
        delta[:g.T] = slope*u/(u*u+.005)
        delta[:g.T, -1] += .25*intercept(g, u, pred)
        if label == 'local_fold':
            delta = fold(g, delta)
        last, step, loss = joint_correction(g, state['cfg'], u, v, delta, log['proposal'])
        models[label] = record(g, (u, last), dict(log, final=loss, centered=step))
    return models


def fit_full(study, p, cache):
    """Fit only the joint model. Use a fresh cache for each training fold."""
    if study.name == 'Computer':
        _, a, b, residual, cfg = pilot_fit(study, p)
        state = dict(a=a, b=b, residual=residual, cfg=cfg)
        models = ratings(study.g, p, state, cache, labels=('full',))
    elif study.name == 'Parkinsons':
        state = {}
        base = train(study, p, cache, capture=state, parts=('full',))
        models = voice(study.g, base, state, cache, full_only=True)
    else:
        raise ValueError(study.name)
    theta, log = models['full']
    if not (0 <= log['final'] <= log['proposal'] <= log['initial'] < np.inf):
        raise ArithmeticError('Invalid target loss')
    if not np.isfinite(theta).all():
        raise ArithmeticError('Invalid coefficient')
    return theta, log


def compare(study, p, cache):
    g, state = study.g, {}
    base = train(study, p, cache, capture=state, parts=('full', 'local', 'global'))
    models = {k: record(g, state[old], base[old][1]) for k, old in
              (('v9', 'full'), ('v9_local', 'local_shift'), ('v9_global', 'global'))}
    if study.name == 'Computer':
        models.update(ratings(g, p, state, cache))
    else:
        models.update(voice(g, base, state, cache))
    for label in LABELS:
        theta, log = models[label]
        if not (0 <= log['final'] <= log['proposal'] <= log['initial'] < np.inf):
            raise ArithmeticError('Invalid target loss')
        if not np.isfinite(theta).all():
            raise ArithmeticError('Invalid coefficient')
        if ('global' in label and log['local_rms']) or ('local' in label and log['task_rms']):
            raise ArithmeticError('Frozen coefficient changed')
    return models
