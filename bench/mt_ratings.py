"""MTPL on Computer with task and low-rank local corrections.

Build and enable the optional single-threaded libraries as in check_cache.py,
plus MTPL_WEBER_LIB from weber.md. Run from the repository root.

    python bench/mt_ratings.py --isolation --cache .cache
    python bench/mt_ratings.py --cache .cache --out results/mt
    python bench/mt_ratings.py --audit results/mt

Development used validation labels only for seeds 1012020 through 1012024.
The fixed study uses 20 fresh 60/20/20 partitions. Each model independently
selects one of 14 profiles by validation RMSE, then refits on 80 percent.
Feature standardization stays fixed from the 60 percent training fold.
All 20 Computer designs appeared across the 190 students' training rows
in these splits. Each student had rated 12 of them at validation time and
16 on refit. This setup tests missing ratings within a known catalogue.
It leaves generalization to entirely new designs untested. The NMSE mean
omits tasks with zero held-out variance and logs their count.

The four development priors and the raw and controlled arms come from
controlled.py. The two new arms use a different rank, residual gain and fusion
penalty, so a difference from controlled cannot be attributed to SVD alone.
"""
from argparse import ArgumentParser
from dataclasses import asdict, replace
from pathlib import Path
from statistics import mean, stdev

import numpy as np

from audit_tuning import check, read
from computer10 import rating_field
from controlled import FIELDS, Fold, candidates
from fast_models import dot, fit, parameters
from repeated import load, partition
from tune import save

SEEDS = range(1080270, 1080290)
ARMS = ('raw', 'controlled', 'svd_start', 'svd')
METRICS = ('rmse', 'nmse', 'mae')
RANK = 5


def plans():
    for i, p in enumerate(candidates('Computer', 'MTPL')):
        for arm in ARMS:
            if arm.startswith('svd'):
                gain = {.01: .75, .025: 1., .05: 1.25, .1: 1.5}[p.residual]
                plan = replace(p, residual=gain, fusion=1/16)
            else:
                plan = p
            yield arm, i, plan


def directions(g, w, cache):
    """Learn corrections entirely from the graph's training rows.

    Project predicted residuals onto each student's unrated part of the
    shared training catalogue. No task's held-out design or label is
    supplied. For local loadings keep four leading directions of the
    neighborhood slopes after removing the field's linear projection.
    """
    residual = g.y-dot(g.x, w[g.task])
    field = rating_field(g, residual, cache)
    z, ids, _, weights = cache['designs']
    unseen = np.ones_like(field)
    unseen[g.task, ids] = 0.
    gram = z.T@(z[None, :, :]*unseen[:, :, None])
    rhs = (unseen*field)@z
    slope = np.linalg.solve(gram+.25*np.eye(g.d), rhs[..., None])[..., 0]
    linear = np.linalg.lstsq(z, field.T, rcond=None)[0].T
    local = (weights@(field-linear@z.T).T).transpose(2, 0, 1)[g.task, ids]
    u, s, vt = np.linalg.svd(local.reshape(g.T, -1, g.d), full_matrices=False)
    k = RANK-1
    return slope, vt[:, :k].transpose(0, 2, 1), (u[:, :, :k]*s[:, None, :k]).reshape(g.n, k)


class Ratings(Fold):
    def __init__(self, x, y, q):
        super().__init__('MTPL', 'Computer', x, y, q)
        self.fields = {}

    def model(self, plan, arm):
        if arm in ('controlled', 'raw'):
            return super().model(plan, 'full' if arm == 'controlled' else 'start')
        g = self.g
        key = (plan.strength, plan.noise)
        if key not in self.fields:
            a, b = self.study.initialize(replace(plan, residual=0.))
            w = a*b[:g.T]
            self.fields[key] = w, *directions(g, w, self.fields)
        w, slope, local, scores = self.fields[key]
        basis = np.empty((g.T, g.d, RANK))
        basis[:, :, 0] = w+plan.residual*slope
        basis[:, :, 1:] = local
        loads = np.zeros((g.T+g.n, RANK))
        loads[:g.T, 0] = 1.
        loads[g.T:, 1:] = .1*scores
        if arm == 'svd_start':
            return parameters(g, basis, loads), {}
        check(arm == 'svd', 'Unknown arm')
        cfg = replace(plan.params(), rank=RANK, outer=2)
        info = {}
        theta, h = fit(g, cfg, initial_pair=(basis, loads), warm_steps=1,
                       rate=plan.rate, diagnostics=info)
        check(np.isfinite(h).all() and np.all(np.diff(h) <= 0), 'Objective increased')
        return theta, dict(initial=h[0], final=h[-1], **info)


def run(raw, seed):
    x, y = partition(*raw, 'Computer', 'MTPL', seed)
    dev = Ratings(x[0], y[0], x[1])
    trials, best = [], {}
    for arm, i, plan in plans():
        values, info = dev.evaluate(plan, arm, y[1])
        score = values['rmse']
        row = dict(method='MTPL', dataset='Computer', seed=seed, arm=arm, trial=i,
                   n_train=dev.g.n, n_val=sum(map(len, y[1])), validation=score,
                   **asdict(plan), **info)
        trials.append(row)
        if arm not in best or score < best[arm][0]['validation']:
            best[arm] = row, plan
    xfit = [np.vstack(pair) for pair in zip(*x[:2], strict=True)]
    yfit = [np.concatenate(pair) for pair in zip(*y[:2], strict=True)]
    final = Ratings(xfit, yfit, x[2])
    rows = []
    for arm, (row, plan) in best.items():
        values, info = final.evaluate(plan, arm, y[2])
        rows.append(dict(**row, n_fit=final.g.n, n_test=sum(map(len, y[2])),
                         **{'fit_'+k: v for k, v in info.items()}, **values))
    return trials, rows


def isolation(cache):
    """Shift only held-out responses, then repeat selection and all refits."""
    from unittest.mock import patch

    seed = SEEDS[0]
    xs, ys = load('Computer', cache)
    ids = [np.arange(len(y)) for y in ys]
    _, splits = partition(xs, ids, 'Computer', 'MTPL', seed)
    changed = [np.array(y, dtype=float, copy=True) for y in ys]
    for y, test in zip(changed, splits[2], strict=True):
        y[test] += 100.

    model = Ratings.model

    def repeat(target):
        fitted = {}

        def capture(self, plan, arm):
            theta, info = model(self, plan, arm)
            if self.g.n == 3040:
                fitted[arm] = theta.copy()
            return theta, info

        with patch.object(Ratings, 'model', capture):
            trials, rows = run((xs, target), seed)
        return trials, rows, fitted

    before, rows, models = repeat(ys)
    after, shifted, refits = repeat(changed)
    check(before == after, 'Test labels changed validation')
    check(set(models) == set(refits) == set(ARMS), 'Incomplete refits')
    for a, b in zip(rows, shifted, strict=True):
        check(a['arm'] == b['arm'] and a['trial'] == b['trial'], 'Selection changed')
        np.testing.assert_array_equal(models[a['arm']], refits[a['arm']])
        check(b['rmse'] > a['rmse']+50., 'Test labels did not affect reported scores')
    print('Shifting test labels preserved every validation trial, choice and refit.')


def benchmark(args):
    args.out.mkdir(parents=True, exist_ok=True)
    logs, scores = args.out/'trials.csv', args.out/'test.csv'
    check(not any(args.out.glob('*.csv')), 'Choose a fresh results folder')
    raw = load('Computer', args.cache)
    trials, rows = [], []
    for seed in SEEDS:
        t, r = run(raw, seed)
        trials.extend(t)
        rows.extend(r)
        save(logs, trials)
        save(scores, rows)
        print('MTPL Computer', seed, flush=True)


def check_fit(row, prefix=''):
    values = {key: row[prefix+key] for key in FIELDS}
    if row['arm'] in ('raw', 'svd_start'):
        check(all(value == '' for value in values.values()), 'Unexpected optimizer steps')
        return
    check(0 <= float(values['final']) <= float(values['initial']) < np.inf,
          'Invalid objective')
    check(0 <= int(values['target_steps']) <= 2, 'Invalid target step count')
    rank = RANK if row['arm'] == 'svd' else 3
    for block, n in (('factor', 190*14), ('local', 3040 if prefix else 2280)):
        check(0 < int(values[block+'_nnz']) <= int(values[block+'_size']) == n*rank,
              'Unexpected factor or loading size')


def summarize(tests):
    """Describe paired splits. They share participants and observations."""
    rows = []
    for arm in ARMS:
        for metric in METRICS:
            values = [float(tests[seed, arm][metric]) for seed in SEEDS]
            info = {}
            for prior in ('raw', 'controlled', 'svd_start'):
                diff = [v-float(tests[s, prior][metric]) for s, v in zip(SEEDS, values)]
                info['delta_'+prior] = mean(diff)
                info['wins_'+prior] = sum(d < 0 for d in diff)
            rows.append(dict(method='MTPL', dataset='Computer', arm=arm, metric=metric,
                             splits=len(values), mean=mean(values), sd=stdev(values),
                             undefined=sum(int(tests[s, arm]['undefined']) for s in SEEDS)
                             if metric == 'nmse' else 0, **info))
    return rows


def audit(folder, write=False):
    trials, rows = (read(folder/(name+'.csv')) for name in ('trials', 'test'))
    check(len(rows) == len(ARMS)*len(SEEDS) and len(trials) == 14*len(rows),
          'Incomplete study')
    check(not set(trials[0]).intersection((*METRICS, 'undefined', 'n_test')),
          'Test data in trial log')
    grid = [(s, arm, i, p) for s in SEEDS for arm, i, p in plans()]
    selected = {}
    for row, (seed, arm, i, plan) in zip(trials, grid, strict=True):
        check(row['method'] == 'MTPL' and row['dataset'] == 'Computer', 'Wrong study')
        check((int(row['seed']), row['arm'], int(row['trial'])) == (seed, arm, i),
              'Wrong split, arm or trial')
        check(int(row['n_train']) == 2280 and int(row['n_val']) == 760, 'Bad split size')
        check(all(float(row[k]) == v for k, v in asdict(plan).items()), 'Grid mismatch')
        check_fit(row)
        value = float(row['validation'])
        check(0 <= value < np.inf, 'Nonfinite validation score')
        key = seed, arm
        if key not in selected or value < float(selected[key]['validation']):
            selected[key] = row
    tests = {}
    for row in rows:
        key = int(row['seed']), row['arm']
        check(key not in tests and key in selected, 'Unknown or duplicate test row')
        check(all(row[k] == v for k, v in selected[key].items()), 'Wrong selected row')
        check(int(row['n_fit']) == 3040 and int(row['n_test']) == 760, 'Wrong refit size')
        check_fit(row, 'fit_')
        check(all(0 <= float(row[k]) < np.inf for k in METRICS), 'Bad metric')
        tests[key] = row
    for seed in SEEDS:
        missing = int(tests[seed, 'svd']['undefined'])
        check(0 <= missing < 190 and
              all(int(tests[seed, a]['undefined']) == missing for a in ARMS),
              'Mismatched zero-variance task counts')
    summary = summarize(tests)
    path = folder/'summary.csv'
    if write:
        save(path, summary)
    expected = [{k: str(v) for k, v in r.items()} for r in summary]
    check(read(path) == expected, 'Incorrect summary')
    print(f'Checked {len(trials)} validation trials and {len(rows)} refits.')
    for row in summary:
        if row['arm'] == 'svd':
            print(row['metric'], round(row['mean'], 6), 'wins against controlled',
                  row['wins_controlled'], 'of', row['splits'])


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--out', type=Path)
    action.add_argument('--audit', type=Path)
    action.add_argument('--isolation', action='store_true')
    parser.add_argument('--cache', default='.cache')
    args = parser.parse_args()
    if args.isolation:
        isolation(args.cache)
    elif args.audit:
        audit(args.audit)
    else:
        benchmark(args)
        audit(args.out, write=True)
