"""School MTPL with a low-dimensional random-coefficient warm start.

See school5.md. The graph, optimizer, Weber predictor and holdout protocol
are shared with mt_search.py. This study only changes the initializer grid.
"""
import argparse
from dataclasses import replace
from pathlib import Path
from time import perf_counter

from mt_search import SearchFold, load, partition, start, templates
from tune import Trial, describe, propose, save
import numpy as np
import optuna


# Zero-based columns in the standardized School design, including the bias.
COLUMNS = np.array([0, 1, 2, 7, 8, 9, 27])
MEDIAN_FRACTION = 3/8
SHARED_RIDGE = .01


class SchoolPrior:
    """Precompute the sufficient statistics for all eight warm starts."""
    def __init__(self, xs, ys):
        self.x = np.vstack(xs)
        self.y = np.concatenate(ys)
        if self.x.shape != (len(self.y), 28) or not np.all(self.x[:, -1] == 1.):
            raise ValueError('Expected 27 standardized School inputs and a bias column')
        self.task = np.repeat(np.arange(len(xs)), list(map(len, xs)))
        # Positive standardized indicators identify the active level.
        # An all-zero raw indicator triple occurs in the School data.
        # Do not pool its residual into an arbitrary observed category.
        columns = self.x[:, 7:10]
        self.group = np.where(columns.max(1) > 0, columns.argmax(1), -1)
        self.gram = np.stack([x.T @ x for x in xs])
        self.cross = np.stack([x.T @ y for x, y in zip(xs, ys, strict=True)])
        self.link = self.gram[:, COLUMNS, :]
        self.reduced = self.link[:, :, COLUMNS]
        self.system = self.gram.sum(0) + SHARED_RIDGE*np.eye(28)
        self.rhs = self.cross.sum(0)

    def coefficients(self, first, second, bias):
        """Eliminate one seven-dimensional block per school."""
        if min(first, second, bias) <= 0:
            raise ValueError('Random-effect penalties must be positive')
        diag = np.diag([first]*3 + [second]*3 + [bias])
        target = self.cross[:, COLUMNS]
        # Rows of coupling solve (Z'Z + D) S = Z'X for each task.
        coupling = np.linalg.solve(self.reduced + diag, self.link)
        h = self.system - np.einsum('tij,tik->jk', self.link, coupling)
        rhs = self.rhs - np.einsum('tij,ti->j', coupling, target)
        shared = np.linalg.solve(h, rhs)
        residual = target - self.link @ shared
        local = np.linalg.solve(self.reduced + diag, residual[..., None])[..., 0]
        coef = np.broadcast_to(shared, self.cross.shape).copy()
        coef[:, COLUMNS] += local
        return coef

    def location(self, coef):
        """Project a pooled median residual adjustment into the original basis."""
        residual = self.y - np.einsum('ij,ij->i', self.x, coef[self.task])
        # The three one-hot levels are standardized. Include the intercept,
        # and use least squares for the linearly dependent column set.
        levels = np.unique(self.group)
        idx = [7, 8, 9, 27]
        design = np.stack([self.x[self.group == i][:, idx].mean(0) for i in levels])
        median = np.array([0. if i < 0 else np.median(residual[self.group == i])
                           for i in levels])
        adjusted = coef.copy()
        adjusted[:, idx] += MEDIAN_FRACTION * np.linalg.lstsq(design, median, rcond=1e-10)[0]
        return adjusted


class SchoolFold(SearchFold):
    def __init__(self, x, y, query):
        super().__init__(x, y, query, 'School', 'MTPL', False)
        self.prior = SchoolPrior(x, y)

    def initialize(self, trial):
        if trial.init != 'school':
            return super().initialize(trial)
        coef = self.prior.coefficients(trial.param.ridge, trial.arg, trial.reg)
        coef = self.prior.location(coef)
        coef[:, -1] -= self.means
        return start(self.g, trial.param, coef), None


def search(fold, target, seed, extra):
    """Use the same fixed/adaptive trial counts, sampler and score as mt_search."""
    base = templates('School')[0]
    pool = [Trial('school', replace(base.param, ridge=r), base.rate, a, b)
            for r in (256., 512.) for a in (128., 256.) for b in (8., 16.)]
    study = optuna.create_study(sampler=optuna.samplers.TPESampler(
        seed=seed, n_startup_trials=3))
    for i, candidate in enumerate(pool):
        study.enqueue_trial(dict(template=i, factor=1., fusion=1., l1=1.,
                                 outer=candidate.param.outer, rate=candidate.rate, warm_steps=1))
    configs, logs = [], []
    tick = perf_counter()
    for i in range(len(pool) + extra):
        trial = study.ask()
        config = propose(trial, pool)
        scores = fold.score(config, 'full', target)
        study.tell(trial, scores['rmse'])
        configs.append(config)
        logs.append(dict(index=i, source='fixed' if i < len(pool) else 'tpe',
                         validation=scores['rmse'], elapsed_s=perf_counter()-tick,
                         **describe(config), **scores))
    winner = min(range(len(logs)), key=lambda j: logs[j]['validation'])
    return configs[winner], winner, logs


def experiment(raw, seed, extra=6, validation_only=False):
    x, y = partition(*raw, 'School', 'MTPL', seed)
    tick = perf_counter()
    dev = SchoolFold(x[0], y[0], x[1])
    setup = perf_counter()-tick
    chosen, i, trace = search(dev, y[1], seed, extra)
    info = dict(method='MTPL', dataset='School', seed=seed, n_train=dev.g.n,
                n_val=sum(map(len, y[1])), optuna_version=optuna.__version__)
    logs = [dict(**info, **r) for r in trace]
    if validation_only:
        return [], logs
    del dev
    tick = perf_counter()
    refit = SchoolFold([np.vstack(v) for v in zip(x[0], x[1])],
                       [np.concatenate(v) for v in zip(y[0], y[1])], x[2])
    setup_test = perf_counter()-tick
    results = refit.score(chosen, 'full', y[2])
    initial = refit.initial_error(chosen, y[2])
    row = dict(**info, n_refit=refit.g.n, n_test=sum(map(len, y[2])),
               index=i, validation=trace[i]['validation'], setup_s=setup,
               search_s=trace[-1]['elapsed_s'], refit_setup_s=setup_test,
               pre_rmse=initial, **describe(chosen), **results)
    return [row], logs


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--seeds', nargs='+', type=int, default=[60270, 70270, 100270])
    ap.add_argument('--repeats', type=int, default=10)
    ap.add_argument('--extra', type=int, default=6)
    ap.add_argument('--out', type=Path, default=Path('results/school'))
    ap.add_argument('--cache', default='.cache')
    ap.add_argument('--validation-only', action='store_true')
    args = ap.parse_args()
    seeds = [base+i for base in args.seeds for i in range(args.repeats)]
    if (not seeds or args.extra < 0 or min(seeds) < 0 or max(seeds) >= 2**32
            or len(set(seeds)) != len(seeds)):
        ap.error('Expected distinct valid seeds and nonnegative extra trials')
    args.out.mkdir(parents=True, exist_ok=True)
    stem = 'School_validation' if args.validation_only else 'School'
    test = args.out / (stem + '.csv')
    history = args.out / (stem + '_trials.csv')
    if test.exists() or history.exists():
        ap.error('Existing records, use another output directory')
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    rows, logs = [], []
    raw = load('School', args.cache)
    for seed in seeds:
        result, trace = experiment(raw, seed, args.extra, args.validation_only)
        rows.extend(result)
        logs.extend(trace)
        save(history, logs)
        save(test, rows)
        print('School', seed, min(r['validation'] for r in trace), flush=True)


if __name__ == '__main__':
    main()
