"""Matched Computer study with a robust, covariance-shrunk MMTPL start."""
from argparse import ArgumentParser
from pathlib import Path
from time import perf_counter

import numpy as np

from balance_check import balance
from fast_models import fit, dot, parameters, queries
from paired_levels import Study, common_start
from repeated import load, partition
from tune import save


def robust_prior(xs, ys, strength, noise_count, iterations=20):
    """Fit a regularized Gaussian task prior on equal-sized training designs.

    The Student weights approximate precision under a scale mixture. Their
    denominator includes posterior uncertainty in the fitted response.
    They change initialization only, never the subsequent SSE or scores.
    """
    x, y = np.stack(xs), np.stack(ys)
    tasks, n, d = x.shape
    if (y.shape != (tasks, n) or strength < 0 or noise_count < 0 or
            iterations < 1 or not np.all(x[:, :, -1] == 1)):
        raise ValueError('Invalid task arrays, prior parameters or intercept')
    center = y.mean()
    spread = y.var(axis=1)
    scale = np.sqrt((spread + strength*spread.mean())/(1+strength)).clip(.25)
    y = (y-center)/scale[:, None]
    gram = x.transpose(0, 2, 1) @ x
    cross = np.einsum('tni,tn->ti', x, y)
    eye = np.eye(d)
    mu = np.linalg.solve(gram.sum(0)+.001*eye, cross.sum(0))
    sigma = max(1e-8, np.mean((y-x@mu)**2))
    noise = np.full(tasks, sigma)
    cov = eye*sigma/d
    for step in range(iterations):
        precision = np.linalg.inv(cov+1e-8*eye)
        c = np.linalg.inv(precision+gram/noise[:, None, None])
        w = np.einsum('tij,tj->ti', c, cross/noise[:, None]+precision@mu)
        mu = w.mean(0)
        cov = c.mean(0) + (w-mu).T@(w-mu)/tasks
        cov = .5*(cov + np.diag(cov.diagonal()))
        residual = y - np.einsum('tni,ti->tn', x, w)
        err = residual**2 + np.einsum('tni,tij,tnj->tn', x, c, x)
        if step >= 5:
            weights = 9/(8+err/noise[:, None])
            gram = (x*weights[:, :, None]).transpose(0, 2, 1) @ x
            cross = np.einsum('tni,tn->ti', x, y*weights)
            err *= weights
        noise = np.maximum((err.sum(1) + noise_count*err.mean())/(n+noise_count), 1e-8)
    w *= scale[:, None]
    w[:, -1] += center
    return w


class ComputerStudy(Study):
    """Keep the same four starting profiles and TPE search as paired_levels."""

    def __init__(self, x, y):
        super().__init__(x, y, 'Computer')

    def initialize(self, plan):
        # The old zero-strength profile now has a small pooled component.
        key = plan.strength+.25, plan.noise
        g = self.g
        if key not in self.cache:
            w = robust_prior(g.xs, self.y, *key)
            w[:, -1] -= self.mu
            self.cache[key] = w, g.y-dot(g.x, w[g.task])
        w, residual = self.cache[key]
        return common_start(g, w, plan.residual*residual)

    def model(self, plan, part):
        tic = perf_counter()
        p = plan.params()
        pair, scalar = balance(self.g, p, self.initialize(plan), part)
        info = dict(scale=scalar, spread_pool=plan.strength+.25)
        theta, h = fit(self.g, p, part, initial_pair=pair, rate=plan.rate, diagnostics=info)
        if not np.isfinite(h).all() or np.any(np.diff(h)>0):
            raise ArithmeticError('Nonmonotone or nonfinite MMTPL objective')
        return theta, dict(fit_s=perf_counter()-tic, initial=h[0], final=h[-1], **info)


def run(raw, seed, extra=6):
    tic = perf_counter()
    x, y = partition(*raw, 'Computer', 'MMTPL', seed)
    study = ComputerStudy(x[0], y[0])
    chosen, trace = study.select(x[1], y[1], seed, extra, ('full', 'local', 'global'))
    elapsed = perf_counter()-tic
    test = queries(study.g, x[2])
    rows = []
    for part, (row, theta, plan) in chosen.items():
        a, b = study.initialize(plan)
        if part == 'global':
            b[study.g.T:] = 0
        initial = study.score(parameters(study.g, a, b), test, y[2])
        rows.append(dict(**row, search_all_s=elapsed, pre_rmse=initial['rmse'],
                         pre_mae=initial['mae'], pre_nmse=initial['nmse'],
                         **study.score(theta, test, y[2])))
    return rows, trace


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, default=150270)
    parser.add_argument('--repeats', type=int, default=10)
    parser.add_argument('--cache', default='.cache')
    parser.add_argument('--out', type=Path, default=Path('results/computer/v5'))
    args = parser.parse_args()
    if args.repeats < 1 or not 0 <= args.seed <= 2**32-args.repeats:
        parser.error('Invalid seed range')
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out/f'Computer_{args.seed}.csv'
    log = path.with_name(path.stem+'_trials.csv')
    if path.exists() or log.exists():
        parser.error('Use a new result folder')
    raw = load('Computer', args.cache)
    rows, trials = [], []
    for seed in range(args.seed, args.seed+args.repeats):
        result, trace = run(raw, seed)
        rows.extend(result)
        trials.extend(trace)
        save(log, trials)
        save(path, rows)
        print('Computer', seed, flush=True)


if __name__ == '__main__':
    main()
