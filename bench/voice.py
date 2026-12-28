"""MMTPL with partially whitened log voice features and local residual starts."""
from argparse import ArgumentParser
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.spatial.distance import cdist

from balance_check import balance
from fast_models import fit, parameters, queries
from paired_levels import Plan, Study, common_start, voice_features
from repeated import load, partition
from tune import save


def whiten(train, val, test):
    """Use subject-specific training scales and one regularized pooled transform."""
    x, v = voice_features(train, val, False)
    _, z = voice_features(train, test, False)
    pooled = np.vstack(x)[:, :-1]
    lam, u = np.linalg.eigh(pooled.T@pooled/len(pooled))
    # Use the symmetric inverse fourth root to damp redundant directions.
    transform = (u*(np.maximum(0, lam)+.01)**(-.25))@u.T
    transform /= max(np.std(pooled@transform), 1e-10)

    def apply(blocks):
        return [np.column_stack((b[:, :-1]@transform, b[:, -1])) for b in blocks]
    return apply(x), apply(v), apply(z)


class Voice(Study):
    def __init__(self, x, y):
        super().__init__(x, y, 'Parkinsons')
        self.systems = []
        for z in x:
            k = np.exp(-cdist(z, z, 'sqeuclidean')/(2*(z.shape[1]-1)))
            k.flat[::len(z)+1] += .25
            self.systems.append(cho_factor(k, overwrite_a=True))

    def options(self):
        starts = [(r, offset, .5) for r in (32., 128.) for offset in (0., .25)]
        settings = [(.0625, .25, .0625, .1), (.5, 2., .25, .35)]
        return [Plan(*s, *p) for p in settings for s in starts]

    def initialize(self, plan):
        key = plan.strength, plan.noise
        if key not in self.cache:
            coef, residuals = [], []
            reg = np.eye(self.g.d)*plan.strength
            reg[-1, -1] = 0.
            for x, y, chol in zip(self.g.xs, self.g.ys, self.systems, strict=True):
                w = np.linalg.solve(x.T@x+reg, x.T@y)
                w[-1] += plan.noise*np.median(y-x@w)
                r = y-x@w
                residuals.append(r-.25*cho_solve(chol, r))
                coef.append(w)
            self.cache[key] = np.stack(coef), np.concatenate(residuals)
        slope, residual = self.cache[key]
        return common_start(self.g, slope, plan.residual*residual)

    def model(self, plan, part):
        tic = perf_counter()
        p = plan.params()
        pair, scale = balance(self.g, p, self.initialize(plan), part)
        info = dict(scale=scale)
        theta, h = fit(self.g, p, part, initial_pair=pair, rate=plan.rate, diagnostics=info)
        if not np.isfinite(h).all() or np.any(np.diff(h)>0):
            raise ArithmeticError('Invalid objective')
        return theta, dict(fit_s=perf_counter()-tic, initial=h[0], final=h[-1], **info)


def run(raw, seed, extra=6):
    if any(np.min(x) <= 0 for x in raw[0]):
        raise ValueError('Positive voice features required')
    split, y = partition([np.log(x) for x in raw[0]], raw[1], 'Parkinsons', 'MMTPL', seed)
    train, val, test = whiten(*split)
    study = Voice(train, y[0])
    chosen, trace = study.select(val, y[1], seed, extra, ('full','local','global'))
    q = queries(study.g, test)
    rows = []
    for part, (row, theta, plan) in chosen.items():
        a, b = study.initialize(plan)
        if part == 'global':
            b[study.g.T:] = 0.
        init = study.score(parameters(study.g, a, b), q, y[2])
        rows.append(dict(**row, pre_rmse=init['rmse'], pre_mae=init['mae'],
                         pre_nmse=init['nmse'], **study.score(theta, q, y[2])))
    return rows, trace


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument('--cache', default='.cache')
    p.add_argument('--out', type=Path, default=Path('results/voice'))
    p.add_argument('--seed', type=int, default=150270)
    p.add_argument('--repeats', type=int, default=10)
    p.add_argument('--extra', type=int, default=6)
    a = p.parse_args()
    if a.repeats < 1 or a.extra < 0 or not 0 <= a.seed <= 2**32-a.repeats:
        p.error('Invalid seed or budget')
    a.out.mkdir(parents=True, exist_ok=True)
    dst, log = (a.out/f'log_{a.seed}{s}.csv' for s in ('', '_trials'))
    if dst.exists() or log.exists():
        p.error('Choose a new path for each run')
    data = load('Parkinsons', a.cache)
    results, trace = [], []
    for seed in range(a.seed, a.seed+a.repeats):
        r, t = run(data, seed, a.extra)
        results.extend(r)
        trace.extend(t)
        save(log, trace)
        save(dst, results)
        print(seed, flush=True)


if __name__ == '__main__':
    main()
