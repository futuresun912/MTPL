"""Matched MTPL and MMTPL fits with an independently selected raw start.

See CONTROLLED.md. Validation and scoring have separate entry points. The
test fold is passed to scoring only after all choices have been frozen.
"""
from argparse import ArgumentParser
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from fast_models import Graph, fit, parameters, queries
from repeated import load, partition
from tune import save

BATCHES = (60270, 70270, 100270, 150270, 260270, 270270)
NAMES = ('Computer', 'Parkinsons')
METHODS = ('MTPL', 'MMTPL')
FIELDS = ('initial', 'final', 'target_steps', 'factor_nnz', 'factor_size',
          'local_nnz', 'local_size')


def provider(name):
    if name == 'Computer':
        import rating_prior as prior
    elif name == 'Parkinsons':
        import voice_prior as prior
    else:
        raise ValueError('Unknown regression data')
    return prior


def arms(method):
    if method not in METHODS:
        raise ValueError('Unknown method')
    return ('full', 'start', 'linear') + (('local', 'global') if method == 'MMTPL' else ())


def lift(g, pair):
    """Represent task slopes and local intercepts exactly in three MTPL bases."""
    a, b = pair
    if g.method != 'MTPL' or a.shape != (g.T, g.d) or b.shape != (g.T+g.n, g.d):
        raise ValueError('Expected task slopes and local coefficients')
    if np.any(b[g.T:, :-1]) or not np.all(g.x[:, -1] == 1.):
        raise ValueError('Expected local offsets only and a constant last column')
    w = a*b[:g.T]
    c = np.zeros((g.T, g.d, 3))
    c[:, :, 0] = w.mean(0)
    c[:, :, 1] = w-w.mean(0)
    c[:, -1, 2] = 1.
    f = np.zeros((g.n+g.T, 3))
    f[:g.T, :2] = 1.
    f[g.T:, 2] = b[g.T:, -1]*a[g.task, -1]
    return c, f


class Fold:
    def __init__(self, method, name, x, y, query, rating_map=False):
        if rating_map:
            if name != 'Computer':
                raise ValueError('The supervised design map is specific to Computer')
            x, query = provider(name).design_coordinates(x, y, query)
        self.study, q = provider(name).prepare(x, y, query)
        base = self.study.g
        self.g = base if method == 'MMTPL' else Graph(base.xs, base.ys, 'MTPL')
        self.q = queries(self.g, q)

    def model(self, plan, part):
        if part in ('start', 'linear'):
            a, b = self.study.initialize(plan)
            if part == 'linear':
                b = b.copy()
                b[self.g.T:] = 0.
            return parameters(self.study.g, a, b), {}
        if self.g.method == 'MMTPL':
            return self.study.model(plan, part)
        if part != 'full':
            raise ValueError('This study only ablates the two levels in MMTPL')
        pair = lift(self.g, self.study.initialize(plan))
        cfg = replace(plan.params(), rank=3, outer=2)
        info = {}
        theta, h = fit(self.g, cfg, initial_pair=pair, warm_steps=1,
                       rate=plan.rate, diagnostics=info)
        if np.any(np.diff(h)>0) or not np.isfinite(h).all():
            raise ArithmeticError('MTPL objective increased')
        return theta, dict(initial=h[0], final=h[-1], **info)

    def evaluate(self, plan, part, y):
        theta, info = self.model(plan, part)
        return self.study.score(theta, self.q, y), {k: info.get(k, '') for k in FIELDS}


def candidates(name, method):
    plans = list(provider(name).plans())
    if len(plans) != 14 or len({(p.strength, p.noise, p.residual) for p in plans}) != 14:
        raise ValueError('Expected 14 different starting profiles')
    if method == 'MTPL':
        factor, fusion, l1 = (1/64, 16., .0625) if name == 'Computer' else (.25, 2., .125)
        plans = [replace(p, factor=factor, fusion=fusion, l1=l1, rate=.1, smooth=.01)
                 for p in plans]
    return plans


def sampler(seed):
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    tpe = optuna.samplers.TPESampler(seed=seed, n_startup_trials=8)
    return optuna.create_study(direction='minimize', sampler=tpe)


def propose(study, base, index):
    """Keep the starting predictor fixed, adapt only target penalties."""
    keys = ('factor', 'fusion', 'l1')
    if index < 8:
        study.enqueue_trial({k: 1. for k in keys})
    trial = study.ask()
    changes = {k: getattr(base, k)*trial.suggest_float(k, .25, 4., log=True) for k in keys}
    return trial, replace(base, **changes)


def select(fold, validation, plans, seed, adaptive=False):
    """Choose each arm from its own validation losses. Never see test rows."""
    trace, choices, evaluated = [], {}, {}
    for part in arms(fold.g.method):
        search = sampler(seed) if adaptive and part not in ('linear', 'start') else None
        best = np.inf
        for i, cfg in enumerate(plans):
            trial, p = propose(search, cfg, i) if search is not None else (None, cfg)
            values, info = fold.evaluate(p, part, validation)
            score = float(values['rmse'])
            if not np.isfinite(score):
                raise ArithmeticError('Invalid validation score')
            if search is not None:
                search.tell(trial, score)
            row = dict(part=part, trial=i, validation=score, **asdict(p), **info)
            trace.append(row)
            evaluated[part, i] = row, p
            if score < best:
                choices[part] = row, p
                best = score
    # Two additional diagnostics. Each borrows an index from a frozen arm.
    for label, index_from, evaluate_as in [('start_at_full', 'full', 'start'),
                                           ('full_at_start', 'start', 'full')]:
        i = choices[index_from][0]['trial']
        choices[label] = evaluated[evaluate_as, i]
    return choices, trace


def score(fold, target, choices):
    results, cached = [], {}
    for label, (row, plan) in choices.items():
        key = row['part'], row['trial']
        if key not in cached:
            cached[key] = fold.evaluate(plan, row['part'], target)
        values, info = cached[key]
        results.append(dict(label=label, n_fit=fold.g.n, n_test=sum(map(len, target)),
                            **row, **{'fit_'+k: v for k, v in info.items()}, **values))
    return results


def run(raw, method, name, seed, adaptive=False, validation_only=False, rating_map=False):
    data = provider(name).transform(raw) if name=='Parkinsons' else raw
    x, y = partition(*data, name, method, seed)
    plans = candidates(name, method)
    dev = Fold(method, name, x[0], y[0], x[1], rating_map)
    chosen, history = select(dev, y[1], plans, seed, adaptive)
    info = dict(method=method, dataset=name, seed=seed, adaptive=int(adaptive),
                n_train=dev.g.n, n_val=sum(map(len, y[1])))
    if rating_map:
        info['rating_map'] = 1
    logs = [dict(**info, **r) for r in history]
    if validation_only:
        return [], logs
    train, responses = x[0], y[0]
    if method == 'MTPL':
        train = [np.vstack(pair) for pair in zip(*x[:2], strict=True)]
        responses = [np.concatenate(pair) for pair in zip(*y[:2], strict=True)]
    final = Fold(method, name, train, responses, x[2], rating_map)
    if method == 'MMTPL':
        np.testing.assert_array_equal(final.g.x, dev.g.x)
    results = score(final, y[2], chosen)
    return [dict(**info, **r) for r in results], logs


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument('method', choices=METHODS)
    p.add_argument('dataset', choices=NAMES)
    p.add_argument('--seeds', type=int, nargs='+', default=BATCHES)
    p.add_argument('--repeats', type=int, default=10)
    p.add_argument('--cache', default='.cache')
    p.add_argument('--out', type=Path, default=Path('results/controlled'))
    mode = p.add_mutually_exclusive_group()
    mode.add_argument('--adaptive', action='store_true')
    mode.add_argument('--rating-map', action='store_true', help='Supervised Computer extension')
    p.add_argument('--validation-only', action='store_true')
    a = p.parse_args()
    seeds = [s+i for s in a.seeds for i in range(a.repeats)]
    if not seeds or min(seeds)<0 or max(seeds)>=2**32 or len(set(seeds))!=len(seeds):
        p.error('Need distinct seeds and positive repeats')
    if a.rating_map and a.dataset != 'Computer':
        p.error('--rating-map is specific to Computer')
    raw = load(a.dataset, a.cache)
    folder = a.out/('mapped' if a.rating_map else 'adaptive' if a.adaptive else 'matched')
    folder.mkdir(parents=True, exist_ok=True)
    for base in a.seeds:
        tag = f'{a.method}_{a.dataset}_{base}' + ('_dev' if a.validation_only else '')
        dst, log = (folder/(tag+s+'.csv') for s in ('', '_trials'))
        if dst.exists() or log.exists():
            p.error('Choose a new output folder')
        results, history = [], []
        for seed in range(base, base+a.repeats):
            r, t = run(raw, a.method, a.dataset, seed, a.adaptive, a.validation_only, a.rating_map)
            results.extend(r)
            history.extend(t)
            save(log, history)
            save(dst, results)
            print(tag, seed, flush=True)


if __name__ == '__main__':
    main()
