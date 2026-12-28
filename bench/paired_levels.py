"""Training-only reparameterization and matched Fig. 5 validation for MMTPL."""
from argparse import ArgumentParser
from dataclasses import dataclass, asdict, replace
from pathlib import Path
from time import perf_counter

import numpy as np
from mt_search import voice_features, style_start
from scipy.linalg import cho_factor, cho_solve
from scipy.spatial.distance import cdist

from repeated import partition, load
from fast_models import Graph, Params, queries, fit, native_predict, metrics, dot, parameters
from initializers import posterior
from tune import save


def voice_ratios(raw):
    """Optional 16-column extension. Replace two nearly redundant measurements."""
    x, y = raw
    z = [a.copy() for a in x]
    for a in z:
        a[:, 4] = a[:, 0]/np.maximum(a[:, 1], 1e-12)
        a[:, 10] = a[:, 7]/np.maximum(a[:, 9], 1e-12)
    return z, y


@dataclass(frozen=True)
class Plan:
    strength: float
    noise: float
    residual: float
    factor: float
    fusion: float
    l1: float
    rate: float
    smooth: float = .01

    def params(self):
        return Params(1, 0, self.residual, self.factor, self.fusion, self.l1,
                      outer=3, inner=2, smooth=self.smooth)


def pool(name):
    # The width of the validation grid is identical for all three levels.
    if name == 'Computer':
        starts = [(0, 8, .03), (0, 4, .12), (1, 8, .03), (.25, 4, .08)]
    elif name == 'Parkinsons':
        starts = [(8, .0, .005), (16, .0, .02), (32, .25, .005), (16, .25, .05)]
    else:
        starts = [(64, .3, .2), (16, 1., .5), (128, .1, .25), (256, .5, .35)]
    settings = [(.0625, .25, .0625, .1), (.5, 2., .25, .35)]
    return [Plan(*s, *p) for p in settings for s in starts]


def common_start(g, slope, shift):
    """Initialize all task beta vectors at a common scale, preserving signs in A.

    A * B_global is the fitted task slope. Local loadings start along the
    intercept and exactly represent the supplied sample corrections.
    """
    if g.method != 'MMTPL' or slope.shape != (g.T, g.d) or shift.shape != (g.n,):
        raise ValueError('Expected MMTPL task slopes and sample offsets')
    if not np.all(g.x[:, -1] == 1):
        raise ValueError('The last input column must be constant one')
    scale = np.sqrt(np.maximum(np.mean(np.abs(slope), axis=0), .01))
    a = slope/scale
    # Centered task intercepts can vanish. Keep a nonzero local direction.
    a[:, -1] = np.sqrt(.1 + np.abs(slope[:, -1]))
    b = np.zeros((g.T+g.n, g.d))
    b[:g.T] = scale
    b[:g.T, -1] = slope[:, -1]/a[:, -1]
    b[g.T:, -1] = shift/a[g.task, -1]
    return a, b


def kernel_residual(x, y, strength, noise):
    """Share a ridge and Gaussian kernel solve across WQ responses."""
    reg = np.eye(x.shape[1])*strength
    reg[-1, -1] *= .01
    w = np.linalg.solve(x.T@x+reg, x.T@y)
    k = np.exp(-cdist(x, x, 'sqeuclidean')/(x.shape[1]-1))
    r = y-x@w
    alpha = cho_solve(cho_factor(k+noise*np.eye(len(k))), r)
    return w.T, (r-noise*alpha).T.ravel()


class Study:
    def __init__(self, x, y, name):
        self.name = name
        self.mu = np.array([v.mean() for v in y])
        self.y = y
        self.g = Graph(x, [v-m for v, m in zip(y, self.mu)], 'MMTPL')
        self.cache = {}

    def initialize(self, plan):
        key = plan.strength, plan.noise
        g = self.g
        if key not in self.cache:
            if self.name == 'WQ':
                w, r = kernel_residual(g.xs[0], np.column_stack(g.ys), *key)
            else:
                if self.name == 'Parkinsons':
                    ridge = np.eye(g.d)*plan.strength
                    ridge[-1, -1] = 0.
                    w = np.stack([np.linalg.solve(x.T@x+ridge, x.T@y)
                                  for x, y in zip(g.xs, g.ys)])
                    w[:, -1] += plan.noise*np.array([np.median(y-x@b)
                                                     for x, y, b in zip(g.xs, g.ys, w)])
                else:
                    if plan.strength == 0:
                        w = posterior(g.xs, self.y, 32, plan.noise)
                    else:
                        w = style_start(g.xs, self.y, *key)
                    w[:, -1] -= self.mu
                r = g.y-dot(g.x, w[g.task])
            self.cache[key] = w, r
        w, r = self.cache[key]
        return common_start(g, w, r*plan.residual)

    def model(self, plan, part):
        tic = perf_counter()
        a, b = self.initialize(plan)
        info = {}
        theta, h = fit(self.g, plan.params(), part, initial_pair=(a, b),
                       rate=plan.rate, diagnostics=info)
        if not np.isfinite(h).all() or np.any(np.diff(h)>0):
            raise ArithmeticError('Nonmonotone or nonfinite MMTPL objective')
        return theta, dict(fit_s=perf_counter()-tic, initial=h[0], final=h[-1], **info)

    def score(self, theta, q, target):
        pred = native_predict(theta, q) + np.repeat(self.mu, list(map(len, target)))
        scores = metrics(target, pred)
        if not np.isfinite(scores['rmse']):
            raise ArithmeticError('Invalid score')
        return scores

    def select(self, xval, yval, seed, extra, parts):
        import optuna
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        q = queries(self.g, xval)
        options = pool(self.name)
        chosen, trace = {}, []
        for part in parts:
            sampler = optuna.samplers.TPESampler(seed=seed, n_startup_trials=len(options))
            study = optuna.create_study(direction='minimize', sampler=sampler)
            best = np.inf
            for i, plan in enumerate(options):
                study.enqueue_trial(dict(start=i % 4, factor=plan.factor, fusion=plan.fusion,
                                         l1=plan.l1, rate=plan.rate))
            for i in range(len(options)+extra):
                trial = study.ask()
                c = options[trial.suggest_int('start', 0, 3)]
                p = replace(c, factor=trial.suggest_float('factor', 1/64, 8, log=True),
                            fusion=trial.suggest_float('fusion', 1/64, 8, log=True),
                            l1=trial.suggest_float('l1', 1/256, 1., log=True),
                            rate=trial.suggest_float('rate', .05, 1., log=True))
                theta, info = self.model(p, part)
                score = self.score(theta, q, yval)['rmse']
                study.tell(trial, score)
                row = dict(seed=seed, dataset=self.name, part=part, trial=i,
                           validation=score, **asdict(p), **info)
                trace.append(row)
                if score < best:
                    chosen[part] = row, theta, p
                    best = score
        return chosen, trace


def run(raw, name, seed, extra=6, parts=('full','local','global'),
        ratios=False, validation_only=False):
    if name not in ('Computer','Parkinsons','WQ') or (ratios and name!='Parkinsons'):
        raise ValueError('Use a Figure 5 dataset and Parkinsons for optional ratios')
    tic = perf_counter()
    x, y = partition(*(voice_ratios(raw) if ratios else raw), name, 'MMTPL', seed)
    if name == 'Parkinsons':
        train, val = voice_features(x[0], x[1], True)
        _, test = voice_features(x[0], x[2], True)
        x = train, val, test
    s = Study(x[0], y[0], name)
    chosen, trace = s.select(x[1], y[1], seed, extra, parts)
    elapsed = perf_counter()-tic
    for t in trace:
        t.update(ratios=int(ratios))
    if validation_only:
        return [], trace
    test = queries(s.g, x[2])
    rows = []
    for part, (row, theta, plan) in chosen.items():
        a, b = s.initialize(plan)
        if part == 'global':
            b[s.g.T:] = 0
        initial = s.score(parameters(s.g, a, b), test, y[2])
        rows.append(dict(**row, search_all_s=elapsed, pre_rmse=initial['rmse'],
                         **s.score(theta, test, y[2])))
    return rows, trace


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument('dataset', choices=['Computer','Parkinsons','WQ'])
    p.add_argument('--cache', default='.cache')
    p.add_argument('--out', type=Path, default=Path('results/levels'))
    p.add_argument('--seed', type=int, default=100270)
    p.add_argument('--repeats', type=int, default=10)
    p.add_argument('--extra', type=int, default=6)
    p.add_argument('--ratios', action='store_true')
    p.add_argument('--validation-only', action='store_true')
    a = p.parse_args()
    if a.repeats < 1 or a.extra < 0 or not 0<=a.seed<=2**32-a.repeats:
        p.error('Invalid trial count or seed range')
    a.out.mkdir(parents=True, exist_ok=True)
    tag = a.dataset + ('_ratios' if a.ratios else '') + f'_{a.seed}'
    if a.validation_only:
        tag += '_dev'
    path = a.out/(tag+'.csv')
    log = a.out/(tag+'_trials.csv')
    if path.exists() or log.exists():
        p.error('Choose a new output path for a new study')
    raw = load(a.dataset, a.cache)
    rows, traces = [], []
    for i in range(a.seed, a.seed+a.repeats):
        r, t = run(raw, a.dataset, i, a.extra, ratios=a.ratios, validation_only=a.validation_only)
        rows.extend(r)
        traces.extend(t)
        save(log, traces)
        save(path, rows)
        print(tag, i, flush=True)


if __name__ == '__main__':
    main()
