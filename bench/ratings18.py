"""Computer continuation with task/local centering. See centering18.md."""
from argparse import ArgumentParser
from copy import copy
from dataclasses import replace
from pathlib import Path

import numpy as np

from audit_tuning import check, read
from centering18 import recenter
from fast_models import fit, parameters, queries
from ratings11 import evaluate
from repeated import load, partition
from sharing17 import RATES, METRICS, history, sequence, strings, warm
from tune import save

SEEDS = range(1810270, 1810290)
STEP = {'MTPL': 1/16, 'MMTPL': .5}


def arms(method):
    common = ('v17', 'local', 'joint')
    return (*common, 'rate_only', 'center_only', 'no_edges') if method == 'MMTPL' else common


def initialize(method, x, y, val, truth):
    f, scores, _, info, state, *_ = warm(method, x, y, val, truth, adaptive=False)
    pair = tuple(a+info['fraction']*z for a, z in
                 zip(state['pair'], state['correction'], strict=True))
    return f, scores, pair, state['cfg']


def continue_fit(g, pair, cfg, *, controls=False):
    """Given a selected warm fit, return joint coefficients and diagnostics."""
    method = g.method
    centered, pre = recenter(g, cfg, pair)
    theta = {}
    trace = dict(start=pre['before'], centered=pre['after'],
                 margin='' if pre['margin'] is None else pre['margin'],
                 certified=int(pre['certified']), pre_drift=pre['drift'])
    for arm in arms(method) if controls else ('joint',):
        graph = g
        if arm == 'no_edges':
            graph = copy(g)
            graph.w = g.w.copy()
            graph.w[g.i < g.T] = 0.
        start = pair if arm in ('v17', 'rate_only') else centered
        rate = RATES[method] if arm in ('v17', 'center_only') else STEP[method]
        part = 'local' if arm == 'local' else 'full'
        details = {}
        theta[arm], losses = fit(graph, replace(cfg, outer=2), part,
                                 initial_pair=start, rate=rate,
                                 diagnostics=details, keep_factors=True)
        trace[arm] = sequence(losses)
        if arm in ('joint', 'v17'):
            final, post = recenter(graph, cfg, details['pair'])
            trace[arm+'_post'] = post['after']
            trace[arm+'_drift'] = post['drift']
            trace[arm+'_certified'] = int(post['certified'])
            change = final[1][:g.T]-details['pair'][1][:g.T]
            trace[arm+'_shift'] = np.linalg.norm(change)
            np.testing.assert_allclose(parameters(g, *final), theta[arm], atol=1e-11, rtol=1e-10)
            # Keep the pre-translation array to avoid rounding in tied queries.
    return theta, trace


def train(method, x, y, val, truth, *, controls=False):
    f, scores, pair, cfg = initialize(method, x, y, val, truth)
    models, trace = continue_fit(f.g, pair, cfg, controls=controls)
    return f, models, dict(trial=int(np.argmin(scores)), validation=sequence(scores), **trace)


def score(method, seed, f, models, trace, test, targets):
    q = queries(f.g, test)
    keys = dict(method=method, seed=seed)
    rows = [dict(**keys, arm=a, **evaluate(f.study, theta, q, targets))
            for a, theta in models.items()]
    return dict(**keys, **trace), rows


def run(raw, method, seed):
    x, y = partition(*raw, 'Computer', method, seed)
    return score(method, seed, *train(method, x[0], y[0], x[1], y[1], controls=True),
                 x[2], y[2])


def files(folder, method):
    return [folder/(method+'_'+name+'.csv') for name in ('trials', 'tests')]


def experiment(folder, method, cache, runner=run):
    folder.mkdir(parents=True, exist_ok=True)
    paths = files(folder, method)
    check(not any(p.exists() for p in paths), 'Use a fresh directory')
    raw = load('Computer', cache)
    logs, tests = [], []
    for seed in SEEDS:
        log, rows = runner(raw, method, seed)
        logs.append(log)
        tests.extend(rows)
        print(method, seed, flush=True)
    save(paths[0], logs)
    save(paths[1], tests)


def validate(log, rows, method, seed):
    check(all(r['method'] == method and int(r['seed']) == seed for r in [log, *rows]),
          'Split mismatch')
    check([r['arm'] for r in rows] == list(arms(method)), 'Arm coverage')
    scores = np.array(log['validation'].split(), float)
    check(len(scores) == 14 and np.isfinite(scores).all() and scores.min() >= 0
          and scores.argmin() == int(log['trial']), 'Invalid selected profile')
    check((method == 'MTPL' and log['margin'] == '') or
          (method == 'MMTPL' and 0 < float(log['margin']) < np.inf), 'Certificate margin')
    check(int(log['certified']) == 1 and 0 <= float(log['pre_drift']) < 1e-8 and
          0 <= float(log['centered']) <= float(log['start']) < np.inf, 'Unsafe centering')
    for arm in arms(method):
        losses = history(log[arm], 3)
        if arm != 'local':
            start = 'start' if arm in ('v17', 'rate_only') else 'centered'
            check(np.isclose(losses[0], float(log[start]), rtol=1e-12), 'Starting loss')
        if arm in ('v17', 'joint'):
            check(0 <= float(log[arm+'_post']) <= losses[-1] and
                  0 <= float(log[arm+'_drift']) < 1e-8 and
                  0 <= float(log[arm+'_shift']) < np.inf and int(log[arm+'_certified']) == 1,
                  'Post-fit translation')
    for r in rows:
        rmse, mae, nmse, pooled, mse, omitted, variance = [
            float(r[k]) for k in (*METRICS, 'mse_all', 'mse_omitted', 'variance')]
        check(all(0 <= x < np.inf for x in [mae, nmse, pooled, mse, omitted, variance])
              and mae <= rmse+1e-12 and rmse**2 <= mse/190+1e-12
              and omitted <= mse and variance > 0 and np.isclose(pooled, mse/variance, rtol=1e-12)
              and r['undefined'] == rows[0]['undefined'] and 0 <= int(r['undefined']) < 190
              and r['variance'] == rows[0]['variance'], 'Inconsistent scores')


def summarize(method, tests):
    for metric in METRICS:
        scores = {a: np.array([float(r[metric]) for r in tests if r['arm'] == a])
                  for a in arms(method)}
        for arm, values in scores.items():
            diff = scores['joint']-values
            yield dict(method=method, metric=metric, arm=arm, count=len(values),
                       mean=values.mean(), sd=values.std(ddof=1), joint_minus_arm=diff.mean(),
                       delta_sd=diff.std(ddof=1), joint_wins=(diff < 0).sum(),
                       ties=(diff == 0).sum(), omitted=sum(int(r['undefined']) for r in tests
                                                          if r['arm'] == arm))


def audit(folder, cache=None, create=False):
    raw = load('Computer', cache) if cache else None
    summary = []
    for method in STEP:
        logs, tests = [read(p) for p in files(folder, method)]
        size = len(arms(method))
        check(len(logs) == len(SEEDS) and len(tests) == size*len(SEEDS), 'Study coverage')
        for j, seed in enumerate(SEEDS):
            rows = tests[j*size:(j+1)*size]
            validate(logs[j], rows, method, seed)
            if j == 0 and raw is not None:
                log, result = run(raw, method, seed)
                check(strings([log, *result]) == [logs[j], *rows], 'Replay mismatch')
        summary.extend(summarize(method, tests))
    path = folder/'summary.csv'
    if create:
        check(not path.exists(), 'Summary exists')
        save(path, summary)
    check(read(path) == strings(summary), 'Summary mismatch')
    print('Checked trial selection, descent, certificates and paired scores')


def small():
    from fast_models import Graph, Params, combine, objective
    from factor_scale import restrict
    rng = np.random.default_rng(180018)
    for method, power in [('MTPL', 1.), ('MMTPL', 1.), ('MMTPL', .5)]:
        for sizes in [(8, 8, 8), (7, 9, 11), (7,)]:
            xs = [rng.normal(size=(n, 5)) for n in sizes]
            g = Graph(xs, [rng.normal(size=n) for n in sizes], method)
            if power == .5:
                g = g.with_power(power)
            cfg = Params(1., 0., 0., .01, 2., .05, rank=3)
            shape = (g.T, 5) if method == 'MMTPL' else (g.T, 5, 3)
            a = rng.normal(size=shape)
            b = rng.normal(size=(g.n+g.T, shape[-1]))
            frozen = b.copy()
            pair, info = recenter(g, cfg, (a, b))
            check(info['certified'] and info['after'] <= info['before'], 'Unexpected rejection')
            np.testing.assert_array_equal(frozen, b)
            np.testing.assert_allclose(combine(g, pair[1]), combine(g, b), atol=1e-12)
            if method == 'MMTPL':
                check(not np.diff(pair[1][:g.T], axis=0).any(), 'Unfused consensus')
            # A folded representation of the same loading sums has the same minimizer.
            folded = restrict(g, (a, b), 'local')
            alt, _ = recenter(g, cfg, folded)
            np.testing.assert_allclose(pair[1], alt[1], atol=1e-12)
            for _ in range(10):
                delta = rng.normal(size=b[:g.T].shape)
                other = b.copy()
                other[:g.T] += delta
                other[g.T:] -= delta[g.task]
                check(objective(g, a, other, cfg)[0]+1e-8 >= info['after'], 'Bad shift')
            if power == 1. and len(sizes) == 3:
                direct, _ = continue_fit(g, (a, b), cfg)
                full, _ = continue_fit(g, (a, b), cfg, controls=True)
                np.testing.assert_array_equal(direct['joint'], full['joint'])
    # A weak graph can make consensus worse. Never force a translated fit.
    g = Graph([np.ones((7, 1))]*2, [np.ones(7), -np.ones(7)], 'MMTPL')
    a = np.ones((2, 1))
    b = np.zeros((16, 1))
    b[:2, 0] = [-1., 1.]
    restored, info = recenter(g, replace(cfg, fusion=0.), (a, b))
    check(info['margin'] < 0 and not info['accepted'], 'Expected weak-graph rejection')
    np.testing.assert_array_equal(restored[1], b)
    with np.testing.assert_raises(ValueError):
        recenter(g, replace(cfg, l1=-1.), (a, b))
    print('Checked both solvers, half power, unequal sizes, translations and rejection')


if __name__ == '__main__':
    p = ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument('--run', choices=STEP)
    for action in ('check', 'summarize', 'audit', 'replay'):
        mode.add_argument('--'+action, action='store_true')
    p.add_argument('--cache', default='.cache')
    p.add_argument('--out', type=Path, default=Path('results/ratings18'))
    args = p.parse_args()
    if args.check:
        small()
    elif args.run:
        experiment(args.out, args.run, args.cache)
    else:
        audit(args.out, args.cache if args.replay else None, args.summarize)
