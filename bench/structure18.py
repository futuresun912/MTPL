"""Supervised one-dimensional partitions for aligned tasks. See structure18.md."""
from argparse import ArgumentParser
from copy import copy
from itertools import product
from pathlib import Path

import numpy as np
from sklearn.tree import DecisionTreeRegressor

import structure16 as base
import structure17 as old
from audit_tuning import check, read
from fast_models import Params, native_predict, parameters, queries
from structure16 import SIZES, NOISE, POWERS, STRENGTHS, METRICS, recovery, rmse
from tune import save

SEEDS = range(1840270, 1840290)
SHAPES = ('axis', 'oblique', 'nuisance')
ARMS = ('v17', 'projected')


def direction(x, residual):
    """Choose a projection from training covariates and multivariate residuals."""
    z = x - x.mean(axis=0)
    _, _, axes = np.linalg.svd(z, full_matrices=False)
    candidates = [np.eye(z.shape[1]), axes]
    if len(axes) >= 2:
        angles = np.arange(1, 90)*np.pi/90.
        candidates.append(np.column_stack((np.cos(angles), np.sin(angles))) @ axes[:2])
    basis = np.vstack(candidates)
    u = z @ basis.T
    order = np.argsort(u, axis=0, kind='stable')
    scores = np.zeros(u.shape[1])
    for shift in range(1, 4):
        diff = residual[order[shift:]] - residual[order[:-shift]]
        scores += (diff**2).mean(axis=(0, 2))
    varying = np.ptp(u, axis=0) > 1e-10
    if not varying.any():
        return basis[0]
    return basis[np.argmin(np.where(varying, scores, np.inf))]


def proposal(g, warm=None):
    """Estimate a shared partition in projected space and refit slopes in raw space."""
    x, y = g.xs[0], np.asarray(g.ys).T
    n = len(x)
    cfg = Params(.5, 0., 1., 2., 0., .015, outer=10, inner=2, smooth=.02)
    if warm is None:
        warm = parameters(g, *base.warm(g, cfg))
    residual = y - x[:, :-1] @ warm[g.start, :-1].T
    axis = direction(x[:, :-1], residual)
    u = x[:, :-1] @ axis[:, None]
    selected = None
    best = old.refit(x, y, np.zeros(n, int))
    for k in range(2, int(np.sqrt(n))+1):
        tree = DecisionTreeRegressor(max_leaf_nodes=k, min_samples_leaf=max(2, int(np.log(n))),
                                     random_state=0)
        leaves = tree.fit(u, residual).apply(u)
        unique, labels = np.unique(leaves, return_inverse=True)
        if len(unique) < k:
            break
        trial = old.refit(x, y, labels)
        if trial[0] < best[0]:
            best, selected = trial, tree
    _, slopes, offsets = best
    a = np.column_stack((slopes.T, np.maximum(offsets.std(axis=0), .01)))
    b = np.zeros((g.T+g.n, g.d))
    b[:g.T, :-1] = np.any(slopes != 0., axis=1)
    b[g.T:, -1] = (offsets/a[:, -1]).T.ravel()
    return (a, b), selected, axis


def project(g, z, axis):
    """Change only nearest-neighbor lookup, keeping the original coefficient basis."""
    lookup = copy(g)
    lookup.xs = [g.xs[0][:, :-1] @ axis[:, None]] * g.T
    q = queries(lookup, [z[:, :-1] @ axis[:, None]] * g.T)
    return (np.vstack([z]*g.T), *q[1:])


def replace_regions(g, rows, models, pair, vx, vy):
    """Reuse every polished v16 fit, substituting the projected candidate for v17's."""
    q = queries(g, [vx]*g.T)
    candidates, trials = {}, []
    graphs = {1.: g, .5: g.with_power(.5)}
    for r in rows:
        if r['stage'] != 'v16':
            continue
        p, f = r['p'], r['strength']
        candidates[p, f, 'v16'] = models[p, f, 'v16']
        trials.append(r)
        cfg = Params(.5, 0., 1., 2., r['fusion'], .015)
        regions, shrink, full, loss, alpha = old.adjust(graphs[p], pair, cfg)
        for stage, value, ratio, fitted in (('regions', full, 1., regions),
                                            ('shrink', loss, alpha, shrink)):
            accepted = value < r['reference']
            scores = dict(validation='', se='', count='', active='')
            if accepted:
                theta = parameters(g, *fitted)
                candidates[p, f, stage] = theta
                scores = old.validation(theta, g, q, vy)
            trials.append(dict(r, stage=stage, loss=value, alpha=ratio,
                               accepted=int(accepted), **scores))
    return trials, candidates


def choose(rows):
    return next(key for fixed, policy, key in old.choices(rows) if policy == 'compact' and not fixed)


def fit(x, y, vx, vy):
    """Fit the projected partition alone, skipping the original tree and its evaluations."""
    check(x.ndim == y.ndim == vx.ndim == vy.ndim == 2 and x.shape[1] == vx.shape[1]
          and x.shape[1] >= 2 and y.shape == (len(x), 3) and vy.shape == (len(vx), 3)
          and len(x) >= 7 and len(vx) >= 2 and np.all(x[:, -1] == 1.)
          and np.all(vx[:, -1] == 1.) and all(np.isfinite(t).all() for t in (x, y, vx, vy)),
          'Expected aligned, finite data with three tasks and a final intercept')
    g, trace, models, (_, warm) = base.train(x, y, vx, vy)
    q = queries(g, [vx]*g.T)
    reference, polished = [], {}
    for (p, f), r in trace.items():
        theta = models['polished', p, f]
        polished[p, f, 'v16'] = theta
        reference.append(dict(p=p, strength=f, stage='v16', fusion=r['fusion'],
                              reference=r['final'], accepted=1, **old.validation(theta, g, q, vy)))
    pair, _, axis = proposal(g, warm)
    updated, candidates = replace_regions(g, reference, polished, pair, vx, vy)
    return g, axis, candidates[choose(updated)]


def predict(model, z, *, projected=False):
    """Predict in the original feature basis. Projection is for neighbor search only."""
    g, axis, theta = model
    check(z.ndim == 2 and len(z) and z.shape[1] == g.d and np.isfinite(z).all()
          and np.all(z[:, -1] == 1.), 'Expected finite queries with an intercept')
    q = project(g, z, axis) if projected else queries(g, [z]*g.T)
    return native_predict(theta, q).reshape(g.T, -1).T


def train(x, y, vx, vy):
    """Return fitted controls and new factors. No structural labels or held-out tests."""
    g, reference, models, raw, tree = old.train(x, y, vx, vy, details=True)
    pair, projected_tree, axis = proposal(g)
    updated, candidates = replace_regions(g, reference, models, pair, vx, vy)
    fits = ((reference, models, raw, tree),
            (updated, candidates, parameters(g, *pair), projected_tree))
    results = {}
    for arm, (rows, collection, proposal_model, partition) in zip(ARMS, fits, strict=True):
        key = choose(rows)
        results[arm] = rows, key, collection[key], proposal_model, partition
    return g, axis, results


def direct(g, z, theta, tree, axis=None):
    """Unpenalized regional proposal with direct tree routing and no objective guard."""
    train = g.xs[0][:, :-1]
    lookup = z[:, :-1]
    owners = np.zeros(len(z), int)
    if tree is not None:
        if axis is not None:
            train, lookup = train @ axis[:, None], lookup @ axis[:, None]
        ids, first = np.unique(tree.apply(train), return_index=True)
        owners = first[np.searchsorted(ids, tree.apply(lookup))]
    return np.einsum('tnd,nd->nt', theta.reshape(g.T, -1, g.d)[:, owners], z)


def generate(seed, noise, shape):
    """Only this synthetic generator uses the true slope support to construct rotations."""
    x, y, region, truth = base.samples(seed, noise)
    if shape == 'oblique':
        x = old.oblique(x, truth)
    elif shape == 'nuisance':
        cols = np.flatnonzero(~np.any(truth[:, :, :-1] != 0., axis=(0, 1)))
        rng = np.random.default_rng(seed+50000)
        orthogonal, _ = np.linalg.qr(rng.normal(size=(len(cols), len(cols))))
        x[:, cols[1]] *= 18.
        x[:, cols] = x[:, cols] @ orthogonal
    else:
        check(shape == 'axis', 'Unknown generator')
    return x, y, region, truth


def run(n, noise, seed, shape, data=None):
    x, y, region, truth = generate(seed, noise, shape) if data is None else data
    g, axis, fitted = train(x[:n], y[:n], x[200:400], y[200:400])
    z, target = x[400:], y[400:]
    q, projected = queries(g, [z]*g.T), project(g, z, axis)
    trials, tests = [], []
    for arm, (rows, key, theta, raw, tree) in fitted.items():
        p, f, stage = key
        meta = dict(n=n, noise=noise, seed=seed, shape=shape, arm=arm)
        trial = [dict(**meta, **r) for r in rows]
        trials.extend(trial)
        pred = direct(g, z, raw, tree, axis if arm == 'projected' else None)
        scores = recovery(theta, region[:n], truth[:, :n])
        tests.append(dict(**meta, p=p, strength=f, stage=stage, **scores,
                          rmse=rmse(theta, q, target), lookup=rmse(theta, projected, target),
                          direct=np.sqrt(np.mean((pred-target)**2, axis=0)).mean()))
    return trials, tests


def paths(folder, n):
    return [folder/f'{n}_{name}.csv' for name in ('trials', 'tests')]


def experiment(folder, n):
    folder.mkdir(exist_ok=True, parents=True)
    files = paths(folder, n)
    check(not any(p.exists() for p in files), 'Use a fresh results directory')
    trials, tests = [], []
    for seed, noise, shape in product(SEEDS, NOISE, SHAPES):
        rows, scores = run(n, noise, seed, shape)
        trials.extend(rows)
        tests.extend(scores)
        if noise == NOISE[-1] and shape == SHAPES[-1]:
            print(n, seed, 'complete', flush=True)
    save(files[0], trials)
    save(files[1], tests)


def verify(trials, tests):
    """Validate training guards, model choice, complexity and recorded metrics."""
    both = {}
    for arm, test in zip(ARMS, tests, strict=True):
        rows = [r for r in trials if r['arm'] == arm]
        common = {}
        n = int(test['n'])
        logged = {}
        for r, key in zip(rows, product(POWERS, STRENGTHS, old.STAGES), strict=True):
            p, f, stage = key
            e, norm, ref, loss, ratio = (float(r[k]) for k in
                                         ('energy', 'norm', 'reference', 'loss', 'alpha'))
            check(key == (float(r['p']), float(r['strength']), r['stage']) and
                  0 < norm < np.inf and 0 < e < np.inf and
                  e == common.setdefault('energy', e) and norm == common.setdefault(p, norm)
                  and float(r['fusion']) == f*e/norm, 'Invalid strength or order')
            check(0 < ref < np.inf and 0 <= loss < np.inf and
                  ref == common.setdefault((p, f), ref) and (stage != 'v16' or ref == loss)
                  and (ratio == 1. if stage != 'shrink' else 0 <= ratio <= 1.) and
                  int(r['accepted']) == int(stage == 'v16' or loss < ref), 'Invalid guard')
            if stage == 'v16':
                values = {k: v for k, v in r.items() if k != 'arm'}
                check(values == both.setdefault(key, values), 'Changed baseline')
            if stage == 'shrink':
                check(loss <= float(logged[p, f, 'regions']['loss'])*(1+1e-12)+1e-12,
                      'Invalid shrinkage')
            if int(r['accepted']):
                check(0 <= float(r['validation']) < np.inf and 0 <= float(r['se']) < np.inf
                      and 3 <= int(r['count']) <= 3*n and 0 <= int(r['active']) <= 12,
                      'Invalid validation')
            else:
                check(all(r[k] == '' for k in ('validation', 'se', 'count', 'active')),
                      'Unexpected validation')
            logged[key] = r
        chosen = choose(rows)
        check(test['arm'] == arm and chosen ==
              (float(test['p']), float(test['strength']), test['stage']), 'Invalid choice')
        active = int(test['active'])
        check(-1 <= float(test['ari']) <= 1 and active == int(logged[chosen]['active'])
              and float(test['groups']) == int(logged[chosen]['count'])/3
              and float(test['f1']) in [2*h/(active+3) for h in
                                        range(max(0, active-9), min(3, active)+1)]
              and all(0 <= float(test[k]) < np.inf for k in
                      ('rel_error', 'rmse', 'lookup', 'direct')), 'Invalid scores')


def summaries(n, noise, shape, scores):
    """Pair all means against v17 compact, including within-lookup effects."""
    def vector(a, k):
        return np.array([float(row[k]) for row in scores if row['arm'] == a])

    for arm in ARMS:
        for metric in (*METRICS, 'lookup', 'direct'):
            values = vector(arm, metric)
            delta = values - vector('v17', metric)
            plain = values - vector('v17', 'rmse') if metric in ('lookup', 'direct', 'rmse') else None
            check(len(values) == len(SEEDS), 'Unexpected seed count')
            yield dict(n=n, noise=noise, shape=shape, arm=arm, metric=metric, seeds=len(values),
                       mean=values.mean(), sd=values.std(ddof=1), delta=delta.mean(),
                       paired_sd=delta.std(ddof=1), higher=sum(delta > 0),
                       lower=sum(delta < 0), ties=sum(delta == 0),
                       vs_plain='' if plain is None else plain.mean(),
                       wins_plain='' if plain is None else sum(plain < 0))


def audit(folder, replay=False, create=False):
    summary = []
    for n in SIZES:
        trials, tests = [read(file) for file in paths(folder, n)]
        grid = list(product(SEEDS, NOISE, SHAPES))
        size = len(ARMS)*len(POWERS)*len(STRENGTHS)*len(old.STAGES)
        check(len(trials) == len(grid)*size and len(tests) == len(grid)*len(ARMS), 'Missing logs')
        for j, (seed, noise, shape) in enumerate(grid):
            rows = trials[j*size:(j+1)*size]
            scores = tests[j*len(ARMS):(j+1)*len(ARMS)]
            for r in [*rows, *scores]:
                check((int(r['n']), int(r['seed']), float(r['noise']), r['shape']) ==
                      (n, seed, noise, shape), 'Split mismatch')
            verify(rows, scores)
            if replay and seed == SEEDS[0]:
                raw, test = run(n, noise, seed, shape)
                check(rows == old.strings(raw) and scores == old.strings(test), 'Replay mismatch')
        for noise, shape in product(NOISE, SHAPES):
            block = [r for r in tests if float(r['noise']) == noise and r['shape'] == shape]
            summary.extend(summaries(n, noise, shape, block))
    old.check_summary(folder, 'summary.csv', summary, create)
    print('Checked both partitions, matched powers, loss guards and frozen choices.')


def small():
    """Check v17 parity, independent prediction, label isolation and audit rejection."""
    n, noise, seed, shape = 32, .45, 1800005, 'oblique'
    raw, scores = run(n, noise, seed, shape)
    verify(raw, scores)
    _, compact, direct_tree = old.follow(n, noise, seed, shape)
    check(all(scores[0][k] == compact[k] for k in ('p', 'strength', 'stage', 'ari', 'f1', 'rmse'))
          and scores[0]['direct'] == direct_tree['direct'], 'Different v17 reference')
    x, y, labels, truth = generate(seed, noise, shape)
    model = fit(x[:n], y[:n], x[200:400], y[200:400])
    g, axis, theta = model
    np.testing.assert_allclose(np.linalg.norm(axis), 1.)
    for key in ('rmse', 'lookup'):
        pred = predict(model, x[400:], projected=key == 'lookup')
        score = np.sqrt(((pred-y[400:])**2).mean(axis=0)).mean()
        np.testing.assert_allclose(score, scores[1][key], rtol=1e-13)
    check(recovery(theta, labels[:n], truth[:, :n])['ari'] == scores[1]['ari'],
          'Direct recovery mismatch')
    with np.testing.assert_raises(ValueError):
        predict(model, x[:, :-1])
    np.testing.assert_array_equal(direction(np.ones((8, 3)), np.zeros((8, 3))), np.eye(3)[0])
    for transform in SHAPES:
        z, response, region, coefficients = generate(seed, noise, transform)
        np.testing.assert_array_equal(response, y)
        np.testing.assert_array_equal(region, labels)
        np.testing.assert_array_equal(coefficients, truth)
        np.testing.assert_array_equal((coefficients*z).sum(axis=2), (truth*x).sum(axis=2))
    y[400:] += 100.
    rows, changed = run(n, noise, seed, shape, (x, y, np.roll(labels, 4), -truth))
    check(raw == rows and all(all(new[k] > prev[k]+90. for k in ('rmse', 'lookup', 'direct'))
                              for new, prev in zip(changed, scores, strict=True)), 'Test leakage')
    for change in (dict(accepted=0), dict(fusion=0.), dict(validation=np.nan)):
        with np.testing.assert_raises(ValueError):
            verify([dict(raw[0], **change), *raw[1:]], scores)
    for change in (dict(lookup=-1.), dict(f1=np.nan), dict(p=0.)):
        with np.testing.assert_raises(ValueError):
            verify(raw, [dict(scores[0], **change), scores[1]])
    print('v17 parity, direct fit, rotation, test isolation and corruption checks passed.')


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--run', type=int, choices=SIZES)
    for name in ('check', 'audit', 'replay', 'summarize'):
        mode.add_argument('--'+name, action='store_true')
    parser.add_argument('--out', type=Path, default=Path('results/structure18'))
    args = parser.parse_args()
    if args.run:
        experiment(args.out, args.run)
    elif args.check:
        small()
    else:
        audit(args.out, args.replay, args.summarize)
