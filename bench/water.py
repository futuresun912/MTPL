"""Robust WQ warm starts for MMTPL with paired full, local and global fits."""
from argparse import ArgumentParser
from dataclasses import asdict
from pathlib import Path

import numpy as np
import optuna
from scipy.linalg import cho_factor, cho_solve
from scipy.spatial.distance import cdist

from fast_models import parameters, queries
from paired_levels import Plan, Study, common_start
from repeated import load, partition
from tune import save


def indicators(raw):
    """Compress the four nonnegative abundance levels, retaining 14 columns."""
    xs, ys = raw
    if any(not np.array_equal(x, xs[0]) for x in xs) or np.min(xs[0]) < 0:
        raise ValueError('WQ requires a shared nonnegative design')
    return [np.sqrt(xs[0])]*len(xs), ys


def robust_slopes(x, y, ridge):
    """Return multivariate ridge and four iterations of Huber reweighting."""
    reg = np.eye(x.shape[1])*ridge
    reg[-1, -1] = 1e-4
    plain = w = np.linalg.solve(x.T@x+reg, x.T@y)
    for _ in range(4):
        r = np.abs(y-x@w)
        limit = np.maximum(.01, 1.5*np.median(r, axis=0))
        weight = np.minimum(1., limit/np.maximum(r, 1e-12))
        xt = x.T[None, :, :]*weight.T[:, None, :]
        rhs = (weight*y).T@x
        w = np.linalg.solve(xt@x+reg, rhs[..., None])[..., 0].T
    return plain, w


# Ridge, fraction of the robust slope, multiple of the median absolute residual.
# Use different ridge strengths even when the local block is absent.
PROFILES = ((512., .4, 6.), (128., .7, 6.), (512., .0, 3.), (64., .4, 3.))


class Water(Study):
    def __init__(self, x, y):
        super().__init__(x, y, 'WQ')
        self.train_y = np.column_stack(self.g.ys)
        self.scale = float(np.median(self.train_y.std(axis=0)))
        self.slopes = {}
        z = self.g.xs[0]
        k = np.exp(-cdist(z, z, 'sqeuclidean')/(2*(z.shape[1]-1)))
        k.flat[::len(z)+1] += .35
        self.chol = cho_factor(k, overwrite_a=True)

    def initialize(self, plan):
        ridge, blend, clip = plan.strength, plan.noise, plan.residual
        key = ridge, blend, clip
        if key not in self.cache:
            x = self.g.xs[0]
            if ridge not in self.slopes:
                self.slopes[ridge] = robust_slopes(x, self.train_y, ridge)
            plain, robust = self.slopes[ridge]
            w = plain + blend*(robust-plain)
            r = self.train_y-x@w
            bound = clip*np.median(np.abs(r), axis=0)
            r = np.clip(r, -bound, bound)
            self.cache[key] = w.T, (r-.35*cho_solve(self.chol, r)).T.ravel()
        return common_start(self.g, *self.cache[key])

    def choose(self, xv, yv, seed, extra=6):
        q = queries(self.g, xv)
        winners, trials = {}, []
        for part in ('full', 'local', 'global'):
            sampler = optuna.samplers.TPESampler(seed=seed, n_startup_trials=8)
            study = optuna.create_study(direction='minimize', sampler=sampler)
            for preset in ((.0625, .25, .0625, .1), (.5, 2., .25, .35)):
                for j in range(len(PROFILES)):
                    study.enqueue_trial(dict(profile=j, **dict(zip(
                        ('factor', 'fusion', 'l1', 'rate'), preset))))
            for i in range(8+extra):
                trial = study.ask()
                j = trial.suggest_int('profile', 0, len(PROFILES)-1)
                p = Plan(*PROFILES[j],
                         trial.suggest_float('factor', 1/64, 8, log=True),
                         trial.suggest_float('fusion', 1/64, 8, log=True),
                         trial.suggest_float('l1', 1/256, 1., log=True),
                         trial.suggest_float('rate', .05, 1., log=True))
                theta, info = self.model(p, part)
                m = self.score(theta, q, yv)
                score = m['rmse']+.7*m['mae']+.25*self.scale*m['nmse']
                if not np.isfinite(score):
                    raise ArithmeticError('Non-finite WQ validation score')
                study.tell(trial, score)
                row = dict(part=part, seed=seed, trial=i, validation=score,
                           val_rmse=m['rmse'], val_mae=m['mae'], val_nmse=m['nmse'],
                           train_scale=self.scale, profile=j, ridge=p.strength,
                           blend=p.noise, clip=p.residual,
                           **{k: v for k, v in asdict(p).items()
                              if k not in ('strength','noise','residual')}, **info)
                trials.append(row)
                if part not in winners or score < winners[part][0]['validation']:
                    winners[part] = row, theta, p
        return winners, trials


def run(raw, seed, extra=6, compress=True):
    x, y = partition(*(indicators(raw) if compress else raw), 'WQ', 'MMTPL', seed)
    s = Water(x[0], y[0])
    winners, trace = s.choose(x[1], y[1], seed, extra)
    # No held-out labels are used by choose or initialize.
    q = queries(s.g, x[2])
    rows = []
    for part, (row, theta, p) in winners.items():
        a, b = s.initialize(p)
        if part == 'global':
            b[s.g.T:] = 0
        start = s.score(parameters(s.g, a, b), q, y[2])
        rows.append(dict(**row, pre_rmse=start['rmse'], pre_mae=start['mae'],
                         pre_nmse=start['nmse'], **s.score(theta, q, y[2])))
    for r in rows+trace:
        r['sqrt_input'] = int(compress)
    return rows, trace


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument('--cache', default='.cache')
    p.add_argument('--out', type=Path, default=Path('results/water'))
    p.add_argument('--seed', type=int, default=150270)
    p.add_argument('--repeats', type=int, default=10)
    p.add_argument('--extra', type=int, default=6)
    p.add_argument('--raw', action='store_true', help='skip square-root preprocessing')
    a = p.parse_args()
    if a.repeats < 1 or a.extra < 0 or not 0 <= a.seed <= 2**32-a.repeats:
        p.error('Invalid seed or budget')
    a.out.mkdir(parents=True, exist_ok=True)
    tag = ('raw' if a.raw else 'sqrt') + f'_{a.seed}'
    dst, log = (a.out/(tag+s+'.csv') for s in ('', '_trials'))
    if dst.exists() or log.exists():
        p.error('Choose a new path for each run')
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    data = load('WQ', a.cache)
    results, trace = [], []
    for seed in range(a.seed, a.seed+a.repeats):
        r, t = run(data, seed, a.extra, not a.raw)
        results.extend(r)
        trace.extend(t)
        save(log, trace)
        save(dst, results)
        print(tag, seed, flush=True)


if __name__ == '__main__':
    main()
