"""MTPL holdouts with training-only, partially pooled warm starts.

Run from the project root. See MT_SEARCH.md for the protocol and caveats.
"""
from repeated import load, partition
from fast_models import Params, start, parameters, native_predict, metrics
from tune import CachedFold, Trial, describe, propose, save
from initializers import posterior
from time import perf_counter
from pathlib import Path
import argparse
import numpy as np
from scipy.special import ndtri

NAMES = ('Sales', 'School', 'Computer', 'Parkinsons')


def mixed_start(xs, ys, slope, intercept):
    """Solve the Gaussian random-coefficient normal equations jointly.

    Penalize deviations about a shared vector. An intercept penalty of zero
    gives each task a free intercept. Eliminate task blocks before solving
    the small shared system. No task-by-task dense matrix is constructed.
    """
    if slope <= 0 or intercept < 0:
        raise ValueError('Invalid random-effect penalties')
    d = xs[0].shape[1]
    gram = np.stack([x.T @ x for x in xs])
    cross = np.stack([x.T @ y for x, y in zip(xs, ys)])
    penalty = np.full(d, slope, dtype=float)
    penalty[-1] = intercept
    inverse = np.linalg.inv(gram + np.diag(penalty))
    transfer = penalty[:, None] * inverse
    system = (transfer @ gram).sum(0) + .001 * np.eye(d)
    shared = np.linalg.solve(system, np.einsum('tij,tj->i', transfer, cross))
    return np.einsum('tij,tj->ti', inverse, cross + penalty * shared)


def voice_ratios(raw):
    """Optional 16-column extension. Replace two nearly redundant measurements."""
    x, y = raw
    z = [a.copy() for a in x]
    for a in z:
        a[:, 4] = a[:, 0]/np.maximum(a[:, 1], 1e-12)
        a[:, 10] = a[:, 7]/np.maximum(a[:, 9], 1e-12)
    return z, y


def _midranks(a, b):
    """Sort all subject columns together, preserving the original tie rule."""
    rows, d = a.shape[0], a.shape[1]-1
    values = a[:, :d].T
    order = np.argsort(values, axis=1, kind='stable')
    cols = np.arange(d)[:, None]
    ranked = values[cols, order]
    if np.all(ranked[:, 1:] != ranked[:, :-1]):
        scores = ndtri((np.arange(rows)+.5)/rows)
        a[order, cols] = scores
        for j in range(d):
            b[:, j] = np.interp(b[:, j], ranked[j], scores)
        return
    # Identify contiguous equal-value runs, including the first in each
    # column. A run spanning zero-based positions [i, i+n) scores at
    # (i+n/2) / rows, exactly as with cumsum(n)-n/2 per column.
    first = np.ones_like(ranked, dtype=bool)
    first[:, 1:] = ranked[:, 1:] != ranked[:, :-1]
    starts = np.flatnonzero(first)
    counts = np.diff(starts, append=ranked.size)
    scores = ndtri((starts % rows+.5*counts)/rows)
    a[order, cols] = np.repeat(scores, counts).reshape(d, rows)
    endpoints = np.cumsum(first.sum(axis=1))
    unique = ranked[first]
    lo = 0
    for j, hi in enumerate(endpoints):
        b[:, j] = np.interp(b[:, j], unique[lo:hi], scores[lo:hi])
        lo = hi


def voice_features(xs, queries, gaussian):
    """Within-subject training scales or Gaussian mid-ranks with tied values."""
    train, test = [], []
    for x, q in zip(xs, queries, strict=True):
        mu = x.mean(0)
        scale = x.std(0)
        scale[scale < 1e-10] = 1.
        mu[-1] = 0.
        a, b = (x-mu)/scale, (q-mu)/scale
        if (gaussian and len(a) and a.shape[1] >= 5 and a.size <= 1_048_576 and
                a.dtype == np.float64 and np.isfinite(a).all()):
            _midranks(a, b)
        elif gaussian:
            for j in range(a.shape[1]-1):
                v, inv, n = np.unique(a[:, j], return_inverse=True, return_counts=True)
                scores = ndtri((n.cumsum() - .5*n) / len(a))
                a[:, j] = scores[inv]
                b[:, j] = np.interp(b[:, j], v, scores)
        train.append(a)
        test.append(b)
    return train, test


def offset_lags(xs, ys):
    """Calibrate the mean of the five standardized lags to response units.

    Use only marginal moments of fitting rows. Do not match or reconstruct
    time indices from overlapping windows.
    """
    y = np.concatenate(ys)
    x = np.vstack(xs)[:, :-1]
    sd = x.std(0)
    sd[sd < 1e-10] = 1
    lag = (np.array([v[:, :-1].mean(0) for v in xs]) - x.mean(0)) / sd
    return y.mean() + y.std() * lag.mean(1) - np.array([v.mean() for v in ys])


def style_start(xs, ys, shrink, noise):
    """Stabilize differences in rating spread before computing EB estimates."""
    var = np.array([y.var() for y in ys])
    sd = np.sqrt(np.maximum((var + shrink * var.mean())/(1+shrink), 1e-10))
    mu = np.concatenate(ys).mean()
    y0 = [(y-mu)/s for y, s in zip(ys, sd)]
    coef = posterior(xs, y0, 32, noise) * sd[:, None]
    coef[:, -1] += mu
    return coef


class SearchFold(CachedFold):
    def initialize(self, trial):
        x, y = self.g.xs, self.response
        r, a, b = trial.param.ridge, trial.arg, trial.reg
        if trial.init == 'lags':
            coef = mixed_start(x, y, r, 0.)
            coef[:, -1] += a * offset_lags(x, y)
        elif trial.init == 'mixed':
            # Scale the three related indicator columns together when fitting
            # the prior, then map the slopes back to the original coordinates.
            factor = np.ones(self.g.d)
            factor[7:10] = b
            coef = mixed_start([v*factor for v in x], y, r, a) * factor
        elif trial.init == 'style':
            coef = style_start(x, y, a, b)
        elif trial.init == 'voice':
            penalty = np.eye(self.g.d)*r
            penalty[-1, -1] = 0
            coef = np.stack([np.linalg.solve(z.T@z + penalty, z.T@v)
                             for z, v in zip(x, y)])
            coef[:, -1] += a*np.array([np.median(v-z@w) for z, v, w in zip(x, y, coef)])
        else:
            return super().initialize(trial)
        coef[:, -1] -= self.means
        return start(self.g, trial.param, coef), None

    def initial_error(self, config, target):
        a, b = self.pair(config.trial)
        pred = native_predict(parameters(self.g, a, b), self.query) + self.offset
        return metrics(target, pred)['rmse']


def templates(name):
    """Eight fixed initializations including unadjusted controls."""
    if name == 'Sales':
        settings = [('lags', r, adj, 0.) for r in (256., 1024.)
                    for adj in (0., 1., 1.5, 2.)]
    elif name == 'School':
        settings = [('mixed', r, bias, level) for r in (512., 1024.)
                    for bias in (8., 32.) for level in (1., 2.)]
    elif name == 'Computer':
        settings = [('eb', 1., 8., 0.), ('eb', 1., np.inf, 0.)]
        settings += [('style', 1., s, noise) for noise in (4., 12.)
                     for s in (.25, 1., 4.)]
    elif name == 'Parkinsons':
        settings = [('voice', r, adj, 0.) for r in (4., 8., 16., 32.)
                    for adj in (0., .25)]
    else:
        raise ValueError(name)
    return [Trial(init, Params(r, 0., .01, 1/64, 16., 1/16, 3, 2, 2, .01),
                  .10, a, b) for init, r, a, b in settings]


def search(fold, validation, name, seed, extra):
    """Replay eight initializations before adaptive TPE. No test inputs."""
    import optuna

    pool = templates(name)
    study = optuna.create_study(sampler=optuna.samplers.TPESampler(
        seed=seed, n_startup_trials=3))
    for j, t in enumerate(pool):
        study.enqueue_trial(dict(template=j, factor=1., fusion=1., l1=1.,
                                 outer=t.param.outer, rate=t.rate, warm_steps=1))
    trace, configs = [], []
    tick = perf_counter()
    for i in range(len(pool)+extra):
        trial = study.ask()
        config = propose(trial, pool)
        scores = fold.score(config, 'full', validation)
        study.tell(trial, scores['rmse'])
        trace.append(dict(index=i, source='fixed' if i < len(pool) else 'tpe',
                          validation=scores['rmse'], elapsed_s=perf_counter()-tick,
                          **describe(config), **scores))
        configs.append(config)
    best = int(np.argmin([r['validation'] for r in trace]))
    return configs[best], best, trace


def experiment(raw, name, seed, extra=6, validation_only=False):
    import optuna

    xs, ys = partition(*raw, name, 'MTPL', seed)

    def prepare(x, y, z):
        if name == 'Parkinsons':
            x, z = voice_features(x, z, True)
        return SearchFold(x, y, z, name, 'MTPL', False)

    tick = perf_counter()
    dev = prepare(xs[0], ys[0], xs[1])
    setup = perf_counter()-tick
    cfg, i, trace = search(dev, ys[1], name, seed, extra)
    info = dict(method='MTPL', dataset=name, seed=seed, n_train=dev.g.n,
                n_val=sum(map(len, ys[1])), optuna_version=optuna.__version__)
    del dev
    logs = [dict(**info, **r) for r in trace]
    if validation_only:
        return [], logs
    tick = perf_counter()
    x = [np.vstack(pair) for pair in zip(xs[0], xs[1])]
    y = [np.concatenate(pair) for pair in zip(ys[0], ys[1])]
    final = prepare(x, y, xs[2])
    setup_test = perf_counter()-tick
    results = final.score(cfg, 'full', ys[2])
    initial = final.initial_error(cfg, ys[2])
    row = dict(**info, n_refit=final.g.n, n_test=sum(map(len, ys[2])),
               index=i, validation=trace[i]['validation'], setup_s=setup,
               search_s=trace[-1]['elapsed_s'], refit_setup_s=setup_test,
               pre_rmse=initial, **describe(cfg), **results)
    return [row], logs


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('name', choices=NAMES)
    ap.add_argument('--seeds', nargs='+', type=int, default=[60270, 70270, 100270])
    ap.add_argument('--repeats', type=int, default=10)
    ap.add_argument('--extra', type=int, default=6)
    ap.add_argument('--out', type=Path, default=Path('results/mt_search'))
    ap.add_argument('--cache', default='.cache')
    ap.add_argument('--validation-only', action='store_true')
    ap.add_argument('--ratios', action='store_true',
                    help='Parkinsons only. Save the voice-ratio extension under OUT/ratios')
    args = ap.parse_args()
    if args.ratios:
        if args.name != 'Parkinsons':
            ap.error('--ratios requires Parkinsons')
        args.out = args.out / 'ratios'
    seeds = [base+i for base in args.seeds for i in range(args.repeats)]
    if (not seeds or args.extra < 0 or min(seeds) < 0 or max(seeds) >= 2**32
            or len(set(seeds)) != len(seeds)):
        ap.error('Expected distinct valid seeds and nonnegative extra trials')
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    args.out.mkdir(parents=True, exist_ok=True)
    stem = args.name + ('_validation' if args.validation_only else '')
    test = args.out / (stem + '.csv')
    history = args.out / (stem + '_trials.csv')
    if test.exists() or history.exists():
        ap.error('Existing records, use another output directory')
    rows, logs = [], []
    raw = load(args.name, args.cache)
    if args.ratios:
        raw = voice_ratios(raw)
    for seed in seeds:
        out, trace = experiment(raw, args.name, seed, args.extra, args.validation_only)
        rows.extend(out)
        logs.extend(trace)
        save(history, logs)
        save(test, rows)
        print(args.name, seed, min(r['validation'] for r in trace), flush=True)


if __name__ == '__main__':
    main()
