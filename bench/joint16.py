"""MMTPL on RF1 from a common warm predictor. See joint16.md."""
from argparse import ArgumentParser
from dataclasses import replace
from pathlib import Path
from time import process_time_ns

import numpy as np
from scipy.sparse import csr_matrix

from audit_tuning import check, read
from factor_scale import restrict
from fast_models import dot, factors, fit, native_predict, objective, parameters, queries
from half_pair import split
from power8 import first_edges
from power11 import KEYS, RATES, STRENGTHS, data, evaluate
from power14 import history, sequence
from river15 import initialize
from tune import save

SEEDS = range(1620270, 1620290)
SIZES = (300, 500)
ARMS = ('v15', 'local', 'folded', 'joint')


def train(g, val, truth, means, *, controls=True):
    """Choose one fit per arm using validation only. Skip controls for routine use."""
    check(g.p == 1., 'Use MMTPL with p = 1')
    base, pair = initialize(g)
    query = queries(g, val)
    # A constant gauge has no NMSE but still contributes to validation RMSE.
    # Cache task boundaries and keep the reduction order of fast_models.metrics.
    n = np.array(list(map(len, truth)))
    check(len(n) == g.T and np.all(n > 0) and list(n) == list(map(len, val)),
          'Expected nonempty aligned validation rows per gauge')
    starts = np.r_[0, n.cumsum()[:-1]]
    targets = np.concatenate(truth)
    offsets = np.repeat(means, n)
    full_dist = g.dist(pair[1])
    norm = g.fusion_norm(full_dist)
    energy = g.y@g.y
    check(0 < norm < np.inf and 0 < energy < np.inf, 'Invalid training energy')
    log, models = [], {}
    shared = proposal(g, *pair)
    if controls:
        models['warm'] = parameters(g, *pair)
        models['proposal'] = parameters(g, pair[0], shared)
    for arm in (ARMS if controls else ('joint',)):
        part = 'local' if arm in ('local', 'folded') else 'full'
        a, b = restrict(g, pair, part)
        if arm == 'v15':
            f = b
        elif arm == 'local':
            f = proposal(g, a, b)
        else:
            _, f = restrict(g, (a, shared), part)
        start_dist = full_dist if part == 'full' else g.dist(b)
        # Along (s*a, f/s) the regularizer is s*A + B/s. Only B
        # depends on the profile. Rescaling preserves all predictions.
        loading = base.l1*np.abs(f).sum()
        factor = base.factor*factors(g, a)
        fusion = 0. if arm == 'v15' else g.fusion_norm(g.dist(f))
        scores, candidates = [], []
        for strength in STRENGTHS:
            cfg = replace(base, fusion=strength*energy/norm, outer=3)
            before = objective(g, a, b, cfg, dist=start_dist)[0]
            scale, candidate, after = 1., (a, b), before
            if arm != 'v15':
                cost = loading + cfg.fusion*fusion
                scale = np.sqrt(cost/factor) if cost > 0 else 1.
                candidate = a*scale, f/scale
                after = objective(g, *candidate, cfg)[0]
            accept = after < before
            theta, h = fit(g, cfg, part, initial_pair=candidate if accept else (a, b),
                           rate=RATES['RF1'])
            check(h[0] == min(before, after), 'Inconsistent initial loss')
            candidates.append(theta)
            error = targets - (native_predict(theta, query) + offsets)
            mse = np.add.reduceat(error*error, starts)/n
            score = np.average(np.sqrt(mse), weights=n)
            check(np.isfinite(score), 'Nonfinite validation RMSE')
            scores.append(score)
            log.append(dict(arm=arm, strength=strength, norm=norm, energy=energy,
                            fusion=cfg.fusion, scale=scale, before=before, proposal=after,
                            accepted=int(accept), loss=sequence(h), validation=scores[-1]))
        models[arm] = candidates[int(np.argmin(scores))]
    return log, models


def proposal(g, a, b):
    """Refit local loadings with correlated lags and compensate the intercept."""
    x = g.xs[0]
    check(g.method == 'MMTPL' and g.d == 65 and g.T == 8 and np.all(a != 0)
          and np.all(x[:, -1] == 1.), 'Expected RF1 factors')
    i, j, weights = first_edges(g)
    adj = csr_matrix((weights, (i, j)), shape=(len(x), len(x)))
    adj = adj + adj.T
    degree = np.diff(adj.indptr)
    lags = np.arange(8)
    covariance = .5**np.abs(lags[:, None]-lags)
    covariance[0] *= np.sqrt(.5)
    covariance[:, 0] *= np.sqrt(.5)
    metric = np.kron(covariance, np.eye(g.T))
    residual = np.column_stack(g.ys)-x@(a*b[:g.T]).T
    out = b.copy()
    local = out[g.T:].reshape(g.T, len(x), g.d)
    for k in np.unique(degree[degree > 0]):
        ids = np.flatnonzero(degree == k)
        nb = adj.indices[adj.indptr[ids, None]+np.arange(k)]
        dx = x[nb, :-1]-x[ids, None, :-1]
        dy = residual[nb]-residual[ids, None]
        length = np.sqrt(np.einsum('nkd,nkd->nk', dx, dx)+2e-5)
        dx /= length[:, :, None]
        dy /= length[:, :, None]
        xt = metric@dx.transpose(0, 2, 1)
        slopes = xt@np.linalg.solve(dx@xt + .1*np.eye(k), dy)
        bias = np.einsum('nd,ndt->nt', x[ids, :-1], slopes)
        local[:, ids, :-1] = slopes.transpose(2, 0, 1)/a[:, None, :-1]
        local[:, ids, -1] = (residual[ids]-bias).T/a[:, -1, None]
    check(np.allclose(dot(g.x, parameters(g, a, out)), g.y, atol=1e-9, rtol=1e-12),
          'Proposal changed center predictions')
    return out


def run(x, y, size, seed):
    graph, val, truth, test, targets, means = split(x, y, 'RF1', seed, size)
    tick = process_time_ns()
    trials, models = train(graph, val, truth, means)
    cpu = process_time_ns()-tick
    query = queries(graph, test)
    meta = dict(size=size, seed=seed, p=graph.p)
    tests = []
    for arm, theta in models.items():
        options = [r for r in trials if r['arm'] == arm]
        trial = int(np.argmin([r['validation'] for r in options])) if options else -1
        tests.append(dict(**meta, arm=arm, trial=trial, **evaluate(theta, query, means, targets)))
    return [dict(**meta, **r) for r in trials], tests, [dict(**meta, cpu_ns=cpu)]


def files(folder, size):
    return [folder/f'{size}_{tag}.csv' for tag in ('trials', 'tests', 'timing')]


def experiment(folder, cache, size):
    folder.mkdir(parents=True, exist_ok=True)
    paths = files(folder, size)
    check(not any(path.exists() for path in paths), 'Use a fresh output directory')
    x, y = data('RF1', cache)
    run(x, y, 100, 1603000)
    tables = [[], [], []]
    for seed in SEEDS:
        for table, rows in zip(tables, run(x, y, size, seed), strict=True):
            table.extend(rows)
        print(size, seed, flush=True)
    for path, rows in zip(paths, tables, strict=True):
        save(path, rows)


def validate(trials, tests):
    """Check a paired split independently of RF1, BLAS and the native kernels."""
    expected = [(name, s) for name in ARMS for s in STRENGTHS]
    check([(r['arm'], float(r['strength'])) for r in trials] == expected, 'Missing trial')
    check([r['arm'] for r in tests] == ['warm', 'proposal', *ARMS], 'Missing test arm')
    norm, energy = (float(trials[0][k]) for k in ('norm', 'energy'))
    starts = {}
    for row in trials:
        before, after, scale, fusion, score = (float(row[k]) for k in
            ('before', 'proposal', 'scale', 'fusion', 'validation'))
        check(all(0 < v < np.inf for v in (before, after, scale, fusion, energy, norm))
              and 0 <= score < np.inf, 'Invalid trial number')
        check(float(row['norm']) == norm and float(row['energy']) == energy
              and fusion == float(row['strength'])*energy/norm, 'Different profile')
        name = row['arm']
        if name == 'v15':
            check(before == after and scale == 1, 'Modified v15')
        key = name in ('v15', 'joint'), float(row['strength'])
        check(before == starts.setdefault(key, before), 'Different starting loss')
        check(int(row['accepted']) == int(after < before), 'Incorrect acceptance')
        loss = history(row['loss'], 4)
        check(loss[0] == min(before, after), 'Incorrect descent history')
    for row in tests:
        check(all(0 <= float(row[k]) < np.inf for k in KEYS), 'Invalid test error')
        scores = [float(r['validation']) for r in trials if r['arm'] == row['arm']]
        choice = int(np.argmin(scores)) if scores else -1
        check(choice == int(row['trial']), 'Wrong validation winner')


def strings(rows):
    return [{k: str(v) for k, v in r.items()} for r in rows]


def audit(folder, cache, replay=False, create=False):
    """Validate all logs, optionally refitting one complete pair per size."""
    source = data('RF1', cache) if replay else None
    summary = []
    for size in SIZES:
        tables = [read(path) for path in files(folder, size)]
        for table, count in zip(tables, (len(ARMS)*len(STRENGTHS), len(ARMS)+2, 1), strict=True):
            check([(int(r['size']), int(r['seed']), float(r['p'])) for r in table]
                  == [(size, seed, 1.) for seed in SEEDS for _ in range(count)],
                  'Size, seed or exponent mismatch')
        for seed in SEEDS:
            trials, tests, timing = [[r for r in t if int(r['seed']) == seed] for t in tables]
            validate(trials, tests)
            check(int(timing[0]['cpu_ns']) > 0, 'Invalid timing')
            if replay and seed == SEEDS[0]:
                actual, answers, _ = run(*source, size, seed)
                check(strings(actual) == trials and strings(answers) == tests, 'Replay mismatch')
        for metric in KEYS:
            values = {arm: np.array([float(r[metric]) for r in tables[1] if r['arm'] == arm])
                      for arm in ('warm', 'proposal', *ARMS)}
            for arm, scores in values.items():
                delta = values['joint'] - scores
                loo = (delta.sum()-delta)/(len(delta)-1)
                summary.append(dict(size=size, metric=metric, arm=arm, repeats=len(scores),
                    mean=scores.mean(), sd=scores.std(ddof=1), joint_minus_arm=delta.mean(),
                    paired_sd=delta.std(ddof=1), median_delta=np.median(delta),
                    loo_min=loo.min(), loo_max=loo.max(),
                    joint_wins=np.sum(delta < 0), ties=np.sum(delta == 0)))
    path = folder/'summary.csv'
    if create:
        check(not path.exists(), 'Summary already exists')
        save(path, summary)
    check(read(path) == strings(summary), 'Summary mismatch')
    print('RF1 paired audit passed')


def check_small():
    from river15 import indices, train as reference
    rng = np.random.default_rng(162)
    x, y = rng.normal(size=(424, 64)), rng.normal(size=(424, 8))
    seed = SEEDS[0]
    train_ids, _, test_ids = indices(len(x), '24', seed)
    x[train_ids[1:8]] = x[train_ids[0]]
    g, val, truth, _, _, means = split(x, y, 'RF1', seed, 24)
    _, pair = initialize(g)
    for b in (pair[1], proposal(g, *pair)):
        a, folded = restrict(g, (pair[0], b), 'local')
        check(not folded[:g.T].any(), 'Task row retained')
        np.testing.assert_array_equal(parameters(g, a, b), parameters(g, a, folded))
    _, original = reference(g, val, truth, means)
    _, models = train(g, val, truth, means)
    np.testing.assert_array_equal(original[1., 'joint'], models['v15'])
    log, direct = train(g, val, truth, means, controls=False)
    check(len(log) == 2 and list(direct) == ['joint'], 'Unexpected control fits')
    np.testing.assert_array_equal(direct['joint'], models['joint'])
    q = queries(g, val)
    check(min(r['validation'] for r in log) ==
          evaluate(direct['joint'], q, means, truth)['rmse'], 'Validation RMSE drift')
    for constant in (1, g.T):
        flat = [np.full_like(t, 2.) if k < constant else t for k, t in enumerate(truth)]
        trace, result = train(g, val, flat, means, controls=False)
        pred = native_predict(result['joint'], q).reshape(g.T, -1) + means[:, None]
        expected = np.sqrt(((pred - np.asarray(flat))**2).mean(axis=1)).mean()
        np.testing.assert_allclose(min(r['validation'] for r in trace), expected, rtol=1e-13)
    trials, tests, _ = run(x, y, 24, seed)
    validate(trials, tests)
    altered = y.copy()
    altered[test_ids] += 100.
    changed, scores, _ = run(x, altered, 24, seed)
    check(changed == trials and all(new['rmse'] > old['rmse']+90
          for old, new in zip(tests, scores, strict=True)), 'Test label isolation')
    for updates in (dict(loss='1 2'), dict(accepted=2), dict(fusion=0.), dict(validation=np.nan)):
        with np.testing.assert_raises(ValueError):
            validate([*trials[:-1], dict(trials[-1], **updates)], tests)
    with np.testing.assert_raises(ValueError):
        validate(trials, [*tests[:-1], dict(tests[-1], trial=1-tests[-1]['trial'])])
    print('RF1 control, parity, held-out labels and audit checks passed')


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=Path('results/joint16'))
    parser.add_argument('--cache', default='.cache')
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--run', type=int, choices=SIZES)
    mode.add_argument('--check', action='store_true')
    mode.add_argument('--summarize', action='store_true')
    mode.add_argument('--audit', action='store_true')
    mode.add_argument('--replay', action='store_true')
    args = parser.parse_args()
    if args.run:
        experiment(args.out, args.cache, args.run)
    elif args.check:
        check_small()
    else:
        audit(args.out, args.cache, replay=args.replay, create=args.summarize)
