"""Cross-fitted calibration directions for the two Computer solvers."""
from argparse import ArgumentParser
import ctypes as ct
from functools import lru_cache
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from audit_tuning import check
from fast_models import Graph, native_predict, parameters, queries
from rating_prior import RatingStudy
from residual_step import designs
from ratings11 import (candidates, catalogue, evaluate, original, prepare_step, profile,
                       proposal, update)
from ratings11_oof import blocks
from repeated import load, partition
from tune import save

ARMS = ('v10', 'v11', 'full')
METHODS = ('MTPL', 'MMTPL')
BASE = 1250270
REPEATS = (1260270, 1270270, 1280270)
RUNS = 20
LOSS = ('initial', 'final', 'fraction')


@lru_cache(maxsize=4)
def _posterior(path):
    """Use LDLᵀ only for well-resolved systems in the Computer posterior."""
    fn = ct.CDLL(path).rating_cov
    matrix = np.ctypeslib.ndpointer(np.float64, ndim=3, flags=('C_CONTIGUOUS', 'ALIGNED'))
    fn.argtypes = [ct.c_int64, matrix, matrix]
    fn.restype = ct.c_int
    identity = np.eye(14)

    def inverse(a):
        if a.ndim == 3 and a.shape[1:] == (14, 14) and a.dtype == np.float64 and len(a):
            result = np.empty(a.shape)
            if not fn(len(a), np.require(a, requirements=['C', 'A']), result):
                # Check both triangles of the original input, even though
                # the symmetric kernel only reads its lower triangle.
                if np.max(np.abs(a @ result - identity)) <= 1e-10:
                    return result
        return np.linalg.inv(a)
    return inverse


class _RatingData:
    """The warm start needs MMTPL-shaped rows, but no MMTPL graph for MTPL."""
    initialize = RatingStudy.initialize
    score = RatingStudy.score

    def __init__(self, g, y, mu, fields):
        self.name, self.y, self.mu = 'Computer', y, mu
        self.cache = {}
        if path := os.environ.get('MTPL_RATING_COV_LIB'):
            self.posterior_inverse = _posterior(path)
        if g.method == 'MMTPL':
            self.g = g
        else:
            # Only for the common warm start. Optimization always uses g itself.
            self.g = SimpleNamespace(method='MMTPL', T=g.T, d=g.d, n=g.n, x=g.x,
                                     y=g.y, xs=g.xs, task=g.task)
        # Share the training design inverse index with the residual graph step.
        _, ids, counts, _ = designs(g, fields)
        x = g.x.reshape(g.T, -1, g.d)
        target = y
        if (not np.isfinite(target).all() or not np.isfinite(x).all() or
                target.shape != x.shape[:2] or not np.all(x[:, :, -1] == 1)):
            raise ValueError('Invalid ratings or intercept')
        self._stats = (x, target, ids, counts, target.mean(), target.var(1),
                       x.transpose(0, 2, 1)@x)


def prepare(method, x, y, query, *, catalogue=None, task_edges=True):
    """Build only the requested graph and cache training-only design statistics."""
    target = np.stack(y)
    mu = target.mean(1)
    g = Graph(x, [v-m for v, m in zip(y, mu, strict=True)], method)
    if not task_edges:
        # Preserve the sorted edge layout required by the native kernels.
        # This study uses p=1, so zero weight removes the term everywhere.
        g.w[g.i < g.T] = 0.
    fields = {} if catalogue is None else {'designs': catalogue}
    study = _RatingData(g, target, mu, fields)
    return SimpleNamespace(g=g, study=study, fields=fields, task_edges=task_edges,
                           q=None if query is None else queries(g, query))


def features(f, theta, setup, q=None):
    """Summarize prediction uncertainty using a training catalogue only."""
    g = f.g
    _, pred, y, sd, contrast = setup
    if q is None:
        q = f.fields['catalogue'][0][0].reshape(g.T, pred.shape[1], -1)
    # Student-average coefficient is only used for calibration covariates.
    w = theta.reshape(g.T, y.shape[1], g.d).mean(1)
    fit = np.einsum('tnd,td->tn', g.x.reshape(g.T, -1, g.d), w)
    mu = f.study.mu[:, None]
    sd = sd[:, None]
    r = pred+mu
    fit_sd = fit.std(1, keepdims=True)
    noise = (y-fit).std(1, keepdims=True)
    slope = w[:, :-1]
    effects = q[:, :, :-1]*slope[:, None, :]
    mean = np.einsum('tnd,d->tn', q[:, :, :-1], slope.mean(0))
    confidence = (noise-.75*sd)/(sd+.35)
    h = np.maximum(sd, .7)

    centered = contrast-contrast.max(axis=2, keepdims=True)

    def anchor(k):
        weights = np.exp(centered/k)
        weights /= weights.sum(axis=2, keepdims=True)
        return np.einsum('tnm,tm->tn', weights, y)-pred

    # Extent of extrapolation outside local and pooled rating ranges.
    lo, hi = y.min(1, keepdims=True), y.max(1, keepdims=True)
    sat = pred-np.clip(pred, lo, hi)
    base = mu.mean()
    total = y+mu
    bound = r-np.clip(r, total.min(), total.max())
    peak = np.abs(slope).max(axis=1, keepdims=True)
    lead = effects[np.arange(g.T), :, np.abs(slope).argmax(axis=1)]
    bias = mu-base
    skew = np.mean(y**3, 1, keepdims=True)/(h*h)
    rel = sd/2.3-1
    terms = [pred, pred*rel, pred*np.minimum(rel, 0.), anchor(.5), anchor(1.5),
             anchor(.15), bias, mean, mean*rel, pred*confidence, mean*confidence,
             lead, lead*peak, lead*confidence, sat, bound, fit.mean(1, keepdims=True),
             pred**3/(h*h), (r-base)**3/20., bias*pred**2/(h*h), skew,
             skew*pred**2/(h*h), pred*fit_sd, pred*(peak/h), np.ones_like(pred)]
    return np.stack(np.broadcast_arrays(*terms), axis=-1), q


def inner(x, y, method, held, *, catalogue=None, probe=None, task_edges=True):
    """Mask the same positions of each student's permuted training block."""
    keep = np.ones(x.shape[1], bool)
    keep[held] = False
    subset = None
    if catalogue is not None:
        # Reuse only design geometry. Every design must occur in the
        # remaining training rows, and counts must exclude masked rows.
        z, ids, _, weights = catalogue
        used = ids.reshape(-1, keep.size)[:, keep].ravel()
        count = np.bincount(used, minlength=len(z))
        check(count.min() > 0, 'Incomplete inner training catalogue')
        subset = z, used, count, weights
    f = prepare(method, list(x[:, keep]), list(y[:, keep]), None, catalogue=subset,
                task_edges=task_edges)
    # A single fixed profile for all inner fits, independent of validation.
    _, pair, cfg, _, _ = original(f, candidates(method)[1])
    if probe is not None:
        probe(f, pair, cfg, held)
    g = f.g
    theta = parameters(g, *pair)
    if os.environ.get('MTPL_WEBER_LIB'):
        # The native solver can evaluate just the masked designs.
        z, ids, _, _ = f.fields['designs']
        unseen = np.ones((g.T, len(z)), bool)
        unseen[g.task, ids] = False
        hidden = x[:, held]
        if catalogue is None:
            matches = (z[None, None, :, :] == hidden[:, :, None, :]).all(-1)
            valid = (matches & unseen[:, None, :]).sum(-1) == 1
        else:
            ids = catalogue[1].reshape(g.T, -1)[:, held]
            valid = unseen[np.arange(g.T)[:, None], ids]
        check(valid.all(), 'Incomplete inner training catalogue')
        q = queries(g, list(hidden))
        pred = native_predict(theta, q).reshape(g.T, -1)
        target = g.y.reshape(g.T, -1)
        sd = target.std(1)
        contrast = -((pred[:, :, None]-target[:, None, :])**2)/(sd*sd+.2)[:, None, None]
        terms, _ = features(f, theta, (None, pred, target, sd, contrast), hidden)
        return terms, y[:, held]-f.study.mu[:, None]-pred
    setup = prepare_step(g, pair, f.fields, theta=theta)
    terms, z = features(f, theta, setup)
    match = (z[:, :, None, :] == x[:, None, held, :]).all(-1)
    check((match.sum(axis=1) == 1).all(), 'Incomplete inner training catalogue')
    idx = np.arange(f.g.T)[:, None], match.argmax(1)
    return terms[idx], y[:, held]-f.study.mu[:, None]-setup[1][idx]


def learn(f, *, folds=4, return_rows=False, probe=None):
    """Pool masked training residuals. Four fits by default, two for a smaller budget."""
    if folds not in (2, 4) or not isinstance(folds, (int, np.integer)):
        raise ValueError('Choose two or four calibration folds')
    x, y = f.g.x.reshape(f.g.T, -1, f.g.d), np.stack(f.study.y)
    catalogue = designs(f.g, f.fields)
    rows = [inner(x, y, f.g.method, held, catalogue=catalogue, probe=probe,
                  task_edges=getattr(f, 'task_edges', True))
            for held in np.array_split(np.arange(x.shape[1]), folds)]
    terms, residual = (np.concatenate(block, axis=1) for block in zip(*rows, strict=True))
    beta = calibrate(terms, residual)
    return (beta, terms, residual) if return_rows else beta


def calibrate(terms, residual):
    """Fit the common ridge map to out-of-fold covariates and errors."""
    weights = (1.+residual.std(axis=1))**(-.5)
    design = (terms*weights[:, None, None]).reshape(-1, terms.shape[-1])
    target = (residual*weights[:, None]).ravel()
    scale = np.maximum(design.std(0), 1e-6)
    scale[-1] = 1.
    design /= scale
    gram = design.T@design+80.*np.eye(len(scale))
    beta = np.linalg.solve(gram, design.T@target)/scale
    check(np.isfinite(beta).all(), 'Invalid calibration coefficients')
    return beta


def direction(g, pair, ridge, residual):
    """Apply a correction via the task loading or the first MTPL basis."""
    slope = np.einsum('tn,tnd->td', residual, ridge)
    a, b = pair
    da, db = np.zeros_like(a), np.zeros_like(b)
    if g.method == 'MMTPL':
        db[:g.T] = slope*a/(a*a+.001)
    else:
        z = b[:g.T, :1]
        da[:, :, 0] = slope*z/(z*z+.001)
    return da, db


def models(f, p, beta, *, full_only=False, capture=None, state=None):
    """Evaluate both corrections at identical fitted factors."""
    return _models(f, p, beta, ('full',) if full_only else ARMS, capture, state)


def _models(f, p, beta, arms, capture=None, state=None):
    """During refit, only compute the corrections selected for this profile."""
    g = f.g
    _, pair, cfg, bound, last = original(f, p)
    theta = parameters(g, *pair)

    def record(t, loss, step):
        return t, dict(initial=bound, final=loss, fraction=step)

    out = {}
    if 'v10' in arms:
        out['v10'] = record(theta, last, 0.)
    if 'v11' in arms or 'full' in arms:
        setup = prepare_step(g, pair, f.fields, theta=theta)
        if capture is not None:
            capture['v10'] = setup[1]
        prior = proposal(g, pair, setup)
        if 'v11' in arms:
            out['v11'] = record(*update(g, pair, prior, cfg, bound, last))
        if 'full' in arms:
            terms, _ = features(f, theta, setup)
            cross = direction(g, pair, setup[0], terms@beta)
            blend = .75 if g.method == 'MTPL' else .875
            joint = tuple(blend*a+.5*b for a, b in zip(prior, cross, strict=True))
            out['full'] = record(*update(g, pair, joint, cfg, bound, last))
            if state is not None:
                state.update(pair=pair, cfg=cfg, setup=setup, terms=terms,
                             correction=joint, bound=bound, last=last)
    return out


def _validation_index(f, counts):
    """Locate validation designs within each student's unrated catalogue."""
    if not os.environ.get('MTPL_WEBER_LIB'):
        return None  # Keep the original NumPy catalogue path for replay.
    x = catalogue(f.g, f.fields)[0][0].reshape(f.g.T, -1, f.g.d)
    tasks = np.repeat(np.arange(f.g.T), counts)
    matches = (x[tasks] == f.q[0][:, None, :]).all(axis=2)
    if (matches.sum(axis=1) == 1).all():
        return tasks, matches.argmax(axis=1)
    return None


def select(f, val, seed, *, full_only=False):
    method = f.g.method
    trace, best = [], {}
    beta = learn(f)
    n = np.array(list(map(len, val)))
    starts = np.r_[0, n.cumsum()[:-1]]
    target, mu = np.concatenate(val), np.repeat(f.study.mu, n)
    idx = _validation_index(f, n)
    for i, p in enumerate(candidates(method)):
        cache = {}
        fits = models(f, p, beta, full_only=full_only, capture=cache)
        for arm, (theta, info) in fits.items():
            if idx is not None and info['fraction'] == 0:
                pred = cache['v10'][idx]  # unmodified fit, including rejected updates
            else:
                pred = native_predict(theta, f.q)
            # Match fast_models.metrics, skipping unused validation MAE and NMSE.
            e = target-(pred+mu)
            score = np.average(np.sqrt(np.add.reduceat(e*e, starts)/n), weights=n)
            check(np.isfinite(score), 'Nonfinite validation score')
            row = dict(method=method, seed=seed, arm=arm, trial=i, n_train=f.g.n,
                       validation=score, **profile(method, p), **info)
            trace.append(row)
            if arm not in best or score < best[arm][0]['validation']:
                best[arm] = row, theta, p
    return best, trace


def run(raw, method, seed, *, predictions=None, full_only=False):
    """Set full_only to skip the two control arms, keeping the same full grid."""
    x, y = partition(*raw, 'Computer', method, seed)
    f = prepare(method, x[0], y[0], x[1])
    best, trace = select(f, y[1], seed, full_only=full_only)
    # Only MTPL refits on the union, including a fresh calibration.
    refit = method == 'MTPL'
    if refit:
        train = [np.vstack(pair) for pair in zip(*x[:2], strict=True)]
        labels = [np.concatenate(pair) for pair in zip(*y[:2], strict=True)]
        f = prepare(method, train, labels, x[2])
        beta = learn(f)
    q = f.q if refit else queries(f.g, x[2])
    tests, states = [], {}
    for arm, (row, theta, p) in best.items():
        if refit and row['trial'] not in states:
            arms = [key for key, (r, _, _) in best.items() if r['trial'] == row['trial']]
            states[row['trial']] = _models(f, p, beta, arms)
        if refit:
            theta, log = states[row['trial']][arm]
        else:
            log = row
        scores, pred = evaluate(f.study, theta, q, y[2], return_prediction=True)
        if predictions is not None:
            predictions[arm] = pred
        fields = {'fit_'+k: log[k] for k in LOSS}
        tests.append(dict(**row, **fields, n_fit=f.g.n, n_test=sum(map(len, y[2])),
                          **scores))
    return tests, trace


def benchmark(raw, method, base, folder):
    ordinary = base == BASE
    stem = ('' if ordinary else 'oof_')+f'{method}_{base}'
    paths = [folder/(stem+suffix) for suffix in ('.csv', '_trials.csv', '_tasks.csv')]
    if any(path.exists() for path in paths):
        raise FileExistsError('Choose fresh output paths')
    folder.mkdir(parents=True, exist_ok=True)
    trials, rows, tasks = [], [], []
    if ordinary:
        for seed in range(BASE, BASE+RUNS):
            selected, trace = run(raw, method, seed)
            rows.extend(selected)
            trials.extend(trace)
            print(method, seed, flush=True)
    else:
        y = np.stack(raw[1])
        errors = {a: np.full_like(y, np.nan, dtype=float) for a in ARMS}
        for seed, fold, test in blocks(raw, method, base):
            predictions = {}
            selected, trace = run(fold, method, seed, predictions=predictions)
            rows.extend(selected)
            trials.extend(trace)
            ids = np.arange(len(y))[:, None], test
            for arm in ARMS:
                errors[arm][ids] = y[ids]-predictions[arm]
            print('OOF', method, seed, flush=True)
        for arm in ARMS:
            e = errors[arm]
            check(np.isfinite(e).all(), 'Incomplete catalogue')
            for t, (error, target) in enumerate(zip(e, y, strict=True)):
                tasks.append(dict(method=method, repeat=base, arm=arm, task=t, n=len(error),
                                  mse=np.mean(error**2), mae=np.mean(abs(error)),
                                  variance=target.var(ddof=1)))
    for path, data in zip(paths, (rows, trials, tasks), strict=True):
        if data:
            save(path, data)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('method', choices=METHODS)
    parser.add_argument('--cache', default='.cache')
    parser.add_argument('--out', type=Path, default=Path('results/ratings12'))
    parser.add_argument('--base', type=int, choices=(BASE, *REPEATS))
    args = parser.parse_args()
    data = load('Computer', args.cache)
    for base in [args.base] if args.base is not None else (BASE, *REPEATS):
        benchmark(data, args.method, base, args.out)
