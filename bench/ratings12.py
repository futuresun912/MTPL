"""Cross-fitted calibration directions for the two Computer solvers."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from audit_tuning import check
from fast_models import native_predict, parameters, queries
from ratings11 import (candidates, evaluate, original, prepare, prepare_step, profile,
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


def features(f, theta, setup):
    """Summarize prediction uncertainty using a training catalogue only."""
    g = f.g
    _, pred, y, sd, contrast = setup
    q = f.fields['catalogue'][0][0].reshape(g.T, pred.shape[1], -1)
    # Student-average coefficient is only used for calibration covariates.
    w = theta.reshape(g.T, y.shape[1], g.d).mean(1)
    fit = np.einsum('tnd,td->tn', np.stack(g.xs), w)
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

    def anchor(k):
        weights = np.exp((contrast-contrast.max(axis=2, keepdims=True))/k)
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


def inner(x, y, method, held):
    """Mask the same positions of each student's permuted training block."""
    keep = np.ones(x.shape[1], bool)
    keep[held] = False
    f = prepare(method, list(x[:, keep]), list(y[:, keep]), list(x[:, held]))
    # A single fixed profile for all inner fits, independent of validation.
    pair = original(f, candidates(method)[1])[1]
    setup = prepare_step(f.g, pair, f.fields)
    terms, z = features(f, parameters(f.g, *pair), setup)
    match = (z[:, :, None, :] == x[:, None, held, :]).all(-1)
    check((match.sum(axis=1) == 1).all(), 'Incomplete inner training catalogue')
    idx = np.arange(f.g.T)[:, None], match.argmax(1)
    return terms[idx], y[:, held]-f.study.mu[:, None]-setup[1][idx]


def learn(f):
    """Use four inner fits once per training fold, pooled over all students."""
    x, y = np.stack(f.g.xs), np.stack(f.study.y)
    rows = [inner(x, y, f.g.method, held)
            for held in np.array_split(np.arange(x.shape[1]), 4)]
    terms, residual = (np.concatenate(block, axis=1) for block in zip(*rows, strict=True))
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


def models(f, p, beta, *, full_only=False):
    """Evaluate both corrections at identical fitted factors."""
    g = f.g
    _, pair, cfg, bound, last = original(f, p)
    theta = parameters(g, *pair)
    setup = prepare_step(g, pair, f.fields)
    prior = proposal(g, pair, setup)
    terms, _ = features(f, theta, setup)
    cross = direction(g, pair, setup[0], terms@beta)
    blend = .75 if g.method == 'MTPL' else .875
    joint = tuple(blend*a+.5*b for a, b in zip(prior, cross, strict=True))

    def record(t, loss, step):
        return t, dict(initial=bound, final=loss, fraction=step)

    if full_only:
        return {'full': record(*update(g, pair, joint, cfg, bound, last))}
    return dict(v10=record(theta, last, 0.),
                v11=record(*update(g, pair, prior, cfg, bound, last)),
                full=record(*update(g, pair, joint, cfg, bound, last)))


def select(f, val, seed):
    method = f.g.method
    trace, best = [], {}
    beta = learn(f)
    for i, p in enumerate(candidates(method)):
        for arm, (theta, info) in models(f, p, beta).items():
            score = f.study.score(theta, f.q, val)['rmse']
            check(np.isfinite(score), 'Nonfinite validation score')
            row = dict(method=method, seed=seed, arm=arm, trial=i, n_train=f.g.n,
                       validation=score, **profile(method, p), **info)
            trace.append(row)
            if arm not in best or score < best[arm][0]['validation']:
                best[arm] = row, theta, p
    return best, trace


def run(raw, method, seed, *, predictions=None):
    x, y = partition(*raw, 'Computer', method, seed)
    f = prepare(method, x[0], y[0], x[1])
    best, trace = select(f, y[1], seed)
    # Only MTPL refits on the union, including a fresh calibration.
    refit = method == 'MTPL'
    if refit:
        train = [np.vstack(pair) for pair in zip(*x[:2], strict=True)]
        labels = [np.concatenate(pair) for pair in zip(*y[:2], strict=True)]
        f = prepare(method, train, labels, x[2])
        beta = learn(f)
    q = queries(f.g, x[2])
    tests, states = [], {}
    for arm, (row, theta, p) in best.items():
        if refit and row['trial'] not in states:
            states[row['trial']] = models(f, p, beta)
        if refit:
            theta, log = states[row['trial']][arm]
        else:
            log = row
        if predictions is not None:
            predictions[arm] = (native_predict(theta, q).reshape(f.g.T, -1)
                                + f.study.mu[:, None])
        fields = {'fit_'+k: log[k] for k in LOSS}
        tests.append(dict(**row, **fields, n_fit=f.g.n, n_test=sum(map(len, y[2])),
                          **evaluate(f.study, theta, q, y[2])))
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
