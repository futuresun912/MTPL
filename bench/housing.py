"""Housing under the inferred PR split, including two explicit feature extensions."""
from argparse import ArgumentParser
from dataclasses import asdict
from pathlib import Path

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.spatial.distance import cdist

from fast_models import Graph, Params, fit, metrics, native_predict, parameters, queries, start
from repeated import load, partition
from tune import save

METHODS = ('MTPL', 'MMTPL')
DESIGNS = ('raw', 'projected', 'indicators', 'spatial')
PARTS = ('full', 'global', 'local', 'start')
BASE = 830270
REPEATS = 30


def folds(raw, seed):
    """Carry two zero flags through the existing split, before standardization."""
    x, y = raw
    augmented = [np.column_stack((a, a[:, 3] == 0, a[:, 1] == 0)) for a in x]
    xx, yy = partition(augmented, y, 'Housing', 'MMTPL', seed)
    flags = np.vstack(xx[0])[:, 6:8]
    if not ((flags.min(0) < 0) & (flags.max(0) > 0)).all():
        raise ValueError('Need both states of each zero flag in the training set')
    return xx, yy


def features(x, design):
    if design in ('raw', 'projected'):
        return x[:, [0, 1, 2, 3, 4, 5, 8]]
    if design not in DESIGNS:
        raise ValueError('Unknown Housing representation')
    a = x.copy()
    a[:, 6:8] = x[:, 6:8] > 0
    a[a[:, 6] > 0, 3] = 0.
    a[a[:, 7] > 0, 1:3] = 0.
    return a


def kernel(x, z):
    """ZIP equality and two length scales on standardized latitudes/longitudes."""
    d = cdist(x[:, 4:6], z[:, 4:6], 'sqeuclidean')
    return (0.4 * (x[:, 0, None] == z[:, 0])
            + 0.6 * np.exp(-d / 0.12) + 0.4 * np.exp(-d / 1.5))


class Coordinates:
    """A separate location effect for each day, fitted on other days' training rows."""
    def __init__(self, x, y, design):
        self.design = design
        self.maps = []
        if design != 'spatial':
            return
        train = [features(a, design) for a in x]
        residuals = []
        for a, b in zip(train, y):
            # Remove a broad linear trend within the source day.
            r = b - b.mean()
            w = np.linalg.solve(a.T @ a + 8 * np.eye(a.shape[1]), a.T @ r)
            residuals.append(r - a @ w)
        for t, a in enumerate(train):
            z = np.vstack(train[:t] + train[t+1:])
            r = np.concatenate(residuals[:t] + residuals[t+1:])
            system = kernel(z, z)
            system.ravel()[::len(z)+1] += 1.
            alpha = cho_solve(cho_factor(system), r)
            scale = np.std(kernel(a, z) @ alpha)
            self.maps.append((z, alpha / max(scale, 1e-8)))

    def transform(self, x):
        out = [features(a, self.design) for a in x]
        if self.design == 'spatial':
            for a, (z, alpha) in zip(out, self.maps, strict=True):
                a[:, 0] = kernel(a, z) @ alpha
        return out


def grid(method):
    """Fourteen distinct ridge/residual starts in every independent arm."""
    for ridge, frac in [(32, .2), (32, .4), (32, .6), (64, .2), (64, .4), (64, .6),
                        (128, .2), (128, .4), (128, .6), (128, .8), (256, .2),
                        (256, .4), (256, .6), (256, .8)]:
        if method == 'MMTPL':
            factor, fusion, l1 = 1/64, 1/64, 1/512
            rate, damping = .2, .2
        elif method == 'MTPL':
            factor, fusion, l1 = .25, .25, 1/16
            rate, damping = .5, 1.
        else:
            raise ValueError(method)
        yield Params(ridge, 1., frac, factor, fusion, l1, 7, 3, 2, .01), rate, damping


def initialize(g, p, prior):
    """Project a training fit into task slopes and local intercepts on the raw graph."""
    if prior is None:
        return start(g, p)
    # Same pooled ridge followed by task-specific residual ridge as in start().
    if g.d != 7 or prior.shape != (g.n, 10):
        raise ValueError('Expected numeric ZIP followed by the spatial representation')
    reg = p.ridge * np.eye(prior.shape[1])
    reg[-1, -1] *= .01
    pooled = np.linalg.solve(prior.T @ prior + reg, prior.T @ g.y)
    w = []
    for x, y in zip(np.split(prior, g.start[1:]), g.ys):
        w.append(pooled + np.linalg.solve(x.T @ x + reg, x.T @ (y - x @ pooled)))
    w = np.stack(w)
    beta = w[:, [0, 2, 3, 4, 5, 6, -1]]
    yhat = np.einsum('ij,ij->i', prior, w[g.task])
    raw = np.einsum('ij,ij->i', g.x, beta[g.task])
    offset = yhat - raw + p.local * (g.y - yhat)
    a, b = start(g, p, beta)
    bias = a[g.task, -1] if g.method == 'MMTPL' else a[g.task, -1, -1]
    b[g.T:, -1] = offset / bias
    return a, b


def score(theta, q, means, y):
    return metrics(y, native_predict(theta, q) + np.repeat(means, list(map(len, y))))


def select(g, val, means, target, prior):
    """Record the strict validation winner separately for every model."""
    best, trace = {}, []
    q = queries(g, val)
    for index, (p, rate, damping) in enumerate(grid(g.method)):
        pair = initialize(g, p, prior)
        for part in PARTS:
            info = dict(initial='', final='', steps=0)
            if part == 'start':
                theta = parameters(g, *pair)
            else:
                theta, h = fit(g, p, part, initial_pair=pair, rate=rate, local_fraction=damping)
                if not np.isfinite(h).all() or (np.diff(h) > 0).any():
                    raise ArithmeticError('Bad objective trace')
                info.update(initial=h[0], final=h[-1], steps=len(h)-1)
            loss = score(theta, q, means, target)['rmse']
            if not np.isfinite(loss):
                raise ArithmeticError('Non-finite validation RMSE')
            trace.append(dict(index=index, part=part, validation=loss, rate=rate,
                              damping=damping, **asdict(p), **info))
            if part not in best or loss < best[part][0]:
                best[part] = loss, index, theta
    return best, trace


def run(x, y, seed, validation_only=False):
    means = np.array([b.mean() for b in y[0]])
    centered = [b - m for b, m in zip(y[0], means)]
    spatial = Coordinates(x[0], y[0], 'spatial')
    spatial_x = spatial.transform(x[0])
    prior = np.column_stack([np.vstack(x[0])[:, 0], np.vstack(spatial_x)])
    pending, history, test = [], [], []
    for design in DESIGNS:
        coord = spatial if design == 'spatial' else Coordinates(x[0], y[0], design)
        train = spatial_x if design == 'spatial' else coord.transform(x[0])
        val = coord.transform(x[1])
        for method in METHODS:
            g = Graph(train, centered, method)
            best, trace = select(g, val, means, y[1], prior if design == 'projected' else None)
            meta = dict(seed=seed, design=design, method=method, n_train=g.n,
                        n_val=sum(map(len, val)), features=g.d-1)
            history.extend(dict(**meta, **row) for row in trace)
            pending.append((meta, coord, g, best))
    if not validation_only:
        for meta, coord, g, best in pending:
            q = queries(g, coord.transform(x[2]))
            for part, (loss, index, theta) in best.items():
                test.append(dict(**meta, part=part, index=index, validation=loss,
                                 n_test=len(q[0]), **score(theta, q, means, y[2])))
    return history, test


def main():
    ap = ArgumentParser(description=__doc__)
    ap.add_argument('--cache', default='.cache')
    ap.add_argument('--out', type=Path, default=Path('results/housing'))
    ap.add_argument('--seed', type=int, default=BASE)
    ap.add_argument('--repeats', type=int, default=REPEATS)
    ap.add_argument('--validation-only', action='store_true')
    args = ap.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    trials, tests = args.out/'trials.csv', args.out/'test.csv'
    if args.repeats < 1 or trials.exists() or tests.exists():
        ap.error('Use a positive repeat count and a fresh output directory')
    raw = load('Housing', args.cache)
    logs, rows = [], []
    for seed in range(args.seed, args.seed+args.repeats):
        history, results = run(*folds(raw, seed), seed, args.validation_only)
        logs.extend(history)
        rows.extend(results)
        print('Housing', seed, len(history), 'trials', flush=True)
    save(trials, logs)
    save(tests, rows)


if __name__ == '__main__':
    main()
