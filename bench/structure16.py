"""Synthetic MMTPL structure recovery and training-only polishing. See structure16.md."""
from argparse import ArgumentParser
from dataclasses import replace
from itertools import product
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.metrics import adjusted_rand_score

from audit_tuning import check, read
from fast_models import Graph, Params, fit, native_predict, objective, parameters, queries, start
from half15 import rescale
from power14 import history, sequence
from tune import save

POWERS = (1., .5)
STRENGTHS = (.15, .6, 2.4, 9.6)
STAGES = ('scaled', 'polished')
SIZES = (100, 200)
NOISE = (.15, .45)
SEEDS = range(1640270, 1640290)


def polish(g, pair, cfg):
    """Try exact local fusions and whole-column sparsification on the training graph."""
    a, b = pair
    best, d = objective(g, a, b, cfg)
    check(g.method == 'MMTPL' and np.isfinite(best), 'Expected finite MMTPL objective')
    local = g.i >= g.T
    i, j, lengths = g.i[local]-g.T, g.j[local]-g.T, d[local]
    chosen = b
    for threshold in np.unique(np.quantile(lengths, np.arange(1, 11)/10)):
        keep = lengths <= threshold
        edges = csr_matrix((np.ones(keep.sum()), (i[keep], j[keep])), shape=(g.n, g.n))
        m, labels = connected_components(edges, directed=False)
        means = np.zeros((m, g.d))
        np.add.at(means, labels, b[g.T:])
        means /= np.bincount(labels)[:, None]
        cand = np.vstack((b[:g.T], means[labels]))
        value = objective(g, a, cand, cfg)[0]
        if value < best:
            best, chosen = value, cand
    merged = best
    b = chosen
    order = np.argsort(np.linalg.norm(parameters(g, a, b), axis=0), kind='stable')
    for k in order:
        u, v = a.copy(), b.copy()
        u[:, k] = v[:, k] = 0.
        value = objective(g, u, v, cfg)[0]
        if value < best:
            best, a, b = value, u, v
    return (a, b), (merged, best)


def samples(seed, noise):
    """Observed covariates, responses and hidden personalized coefficients."""
    rng = np.random.default_rng(seed)
    x = rng.normal(0., .15, (600, 13))
    x[:, 0] = rng.uniform(-3., 3., len(x))
    x[:, -1] = 1.
    region = np.digitize(x[:, 0], [-1.5, 0., 1.5])
    theta = np.zeros((3, len(x), x.shape[1]))
    cols = rng.choice(np.arange(1, 12), 3, replace=False)
    theta[:, :, cols] = rng.choice([-1., 1.], (3, 1, 3))*rng.uniform(2., 4., (3, 1, 3))
    theta[:, :, -1] = np.outer([1., -.8, 1.2], np.array([-.8, .4, 1.6, -1.2])[region])
    y = np.einsum('nd,tnd->nt', x, theta) + noise*rng.normal(size=(len(x), 3))
    return x, y, region, theta


def rmse(theta, q, y):
    residual = native_predict(theta, q).reshape(y.T.shape)-y.T
    return np.sqrt(np.mean(residual**2, axis=1)).mean()


def warm(g, cfg):
    """Joint robust ridge initialization from training graph differences, shared X only."""
    x = g.xs[0]
    check(g.method == 'MMTPL' and np.all(x[:, -1] == 1)
          and all(np.array_equal(t, x) for t in g.xs), 'Expected aligned MMTPL tasks with bias')
    y = np.asarray(g.ys).T
    keep = (g.i >= g.T) & (g.i < g.T+len(x))
    i, j = g.i[keep]-g.T, g.j[keep]-g.T
    z, target = x[i]-x[j], y[i]-y[j]
    weights = np.ones(len(i))
    for _ in range(5):
        w = np.linalg.solve((z.T*weights)@z + cfg.ridge*np.eye(g.d), (z.T*weights)@target)
        weights = 1/np.maximum(.2, np.linalg.norm(target-z@w, axis=1))
    w[-1] = (y-x@w).mean(axis=0)
    return start(g, cfg, w.T)


def train(x, y, vx, vy):
    """Common starts, validation only. No test rows, regions or true coefficients."""
    g = Graph([x]*y.shape[1], list(y.T), 'MMTPL')
    q = queries(g, [vx]*g.T)
    base = Params(.5, 0., 1., 2., 0., .015, outer=10, inner=2, smooth=.02)
    a, b = warm(g, base)
    energy = g.y@g.y
    d = g.dist(b)
    trials, models = {}, {}
    for graph in (g, g.with_power(.5)):
        norm = graph.fusion_norm(d)
        for frac in STRENGTHS:
            cfg = replace(base, fusion=frac*energy/norm)
            initial = objective(graph, a, b, cfg, dist=d)[0]
            info = {}
            first = rescale(graph, a, b, cfg)
            raw, h = fit(graph, cfg, initial_pair=first, diagnostics=info, keep_factors=True)
            pair, losses = polish(graph, info['pair'], cfg)
            new = parameters(graph, *pair)
            key = graph.p, frac
            models['scaled', graph.p, frac] = raw
            models['polished', graph.p, frac] = new
            trials[key] = dict(p=graph.p, strength=frac, energy=energy, norm=norm,
                               fusion=cfg.fusion, initial=initial, history=sequence(h),
                               merged=losses[0], final=losses[1], scaled=rmse(raw, q, vy),
                               polished=rmse(new, q, vy))
    return g, trials, models, (parameters(g, *start(g, base)), parameters(g, a, b))


def choices(trials):
    for stage in STAGES:
        cost = np.array([[float(trials[p, f][stage]) for p in POWERS] for f in STRENGTHS])
        shared = STRENGTHS[cost.mean(axis=1).argmin()]
        for p, i in zip(POWERS, cost.argmin(axis=0), strict=True):
            yield stage, p, 'independent', STRENGTHS[i]
            yield stage, p, 'shared', shared


def recovery(model, region, truth):
    """Use effective coefficients to avoid sensitivity to factor rescaling."""
    theta = model.reshape(truth.shape)
    labels = [np.unique(t, axis=0, return_inverse=True)[1] for t in theta]
    active = np.any(theta[:, :, :-1] != 0, axis=(0, 1))
    actual = np.any(truth[:, :, :-1] != 0, axis=(0, 1))
    return dict(ari=np.mean([adjusted_rand_score(region, z) for z in labels]),
                groups=np.mean([len(np.unique(z)) for z in labels]), active=active.sum(),
                f1=2*np.sum(active & actual)/(active.sum()+actual.sum()),
                rel_error=np.linalg.norm(theta-truth)/np.linalg.norm(truth))


def run(n, noise, seed):
    return assess(n, noise, seed, *samples(seed, noise))


def assess(n, noise, seed, x, y, region, truth):
    g, trials, models, starts = train(x[:n], y[:n], x[200:400], y[200:400])
    decisions = list(choices(trials))
    q = queries(g, [x[400:]]*g.T)
    meta = dict(n=n, noise=noise, seed=seed)
    raw, robust = [rmse(theta, q, y[400:]) for theta in starts]
    edges = g.i >= g.T
    labels = np.tile(region[:n], g.T)
    cross = np.mean(labels[g.i[edges]-g.T] != labels[g.j[edges]-g.T])
    scores, seen = [], {}
    for stage, p, policy, frac in decisions:
        key = stage, p, frac
        if key not in seen:
            theta = models[key]
            seen[key] = dict(**recovery(theta, region[:n], truth[:, :n]),
                             rmse=rmse(theta, q, y[400:]))
        scores.append(dict(**meta, stage=stage, p=p, policy=policy, strength=frac,
                           **seen[key], ridge=raw, warm=robust, cross=cross))
    return [dict(**meta, **row) for row in trials.values()], scores


def experiment(folder):
    folder.mkdir(parents=True, exist_ok=True)
    names = [folder/f'{stem}.csv' for stem in ('trials', 'tests')]
    check(not any(f.exists() for f in names), 'Use a fresh results folder')
    trials, tests = [], []
    for n, noise, seed in product(SIZES, NOISE, SEEDS):
        a, b = run(n, noise, seed)
        trials.extend(a)
        tests.extend(b)
        if seed == SEEDS[-1]:
            print(n, noise, 'complete', flush=True)
    save(names[0], trials)
    save(names[1], tests)


METRICS = ('ari', 'f1', 'groups', 'active', 'rel_error', 'rmse')


def verify(trials, tests):
    """Audit the training budgets, choices and score consistency without fitting."""
    fields = {'n', 'noise', 'seed', 'p', 'strength'}
    log, costs, scores, repeated, common = {}, {}, {}, {}, {}
    for r in trials:
        key = p, f = float(r['p']), float(r['strength'])
        check(r.keys() == fields | {'energy', 'norm', 'fusion', 'initial', 'history',
                                    'merged', 'final', *STAGES}
              and p in POWERS and f in STRENGTHS and key not in log
              and all(0 <= float(r[s]) < np.inf for s in STAGES), 'Invalid trial')
        e, norm, initial = (float(r[k]) for k in ('energy', 'norm', 'initial'))
        check(0 < e < np.inf and 0 < norm < np.inf and 0 < initial < np.inf
              and e == common.setdefault('energy', e) and norm == common.setdefault(p, norm)
              and float(r['fusion']) == f*e/norm
              and np.isclose(initial, common.setdefault(('init', f), initial), rtol=1e-12),
              'Invalid fusion matching')
        h = history(r['history'], 11)
        merged, final = float(r['merged']), float(r['final'])
        check(0 <= final <= merged <= h[-1] <= h[0] <= initial and h[-1] > 0, 'Objective increased')
        costs[key] = h[-1], merged, final
        log[key] = r
    check(len(log) == len(POWERS)*len(STRENGTHS), 'Missing trials')
    selected = {(s, p, policy): f for s, p, policy, f in choices(log)}
    for r in tests:
        key = stage, p, _ = r['stage'], float(r['p']), r['policy']
        f = float(r['strength'])
        check(r.keys() == fields | {'stage', 'policy', *METRICS, 'ridge', 'warm', 'cross'}
              and key in selected and selected[key] == f and key not in scores,
              'Validation choice mismatch')
        vals = tuple(float(r[k]) for k in METRICS)
        ari, f1, groups, active, err, rmse_test = vals
        check(-1 <= ari <= 1 and 1 <= groups <= int(r['n']) and (groups*3).is_integer()
              and 0 <= active <= 12 and active.is_integer()
              and f1 in [2*tp/(3+active) for tp in range(max(0, int(active)-9),
                                                         min(int(active), 3)+1)]
              and 0 <= err < np.inf and 0 <= rmse_test < np.inf
              and vals == repeated.setdefault((stage, p, f), vals), 'Invalid recovery score')
        for k in ('cross', 'warm', 'ridge'):
            v = float(r[k])
            check(0 <= v < np.inf and (k != 'cross' or v <= 1)
                  and v == common.setdefault(k, v), 'Invalid controls')
        scores[key] = r
    check(scores.keys() == selected.keys(), 'Missing selections')
    return scores, costs


def summary(n, noise, runs):
    for stage, policy in product(STAGES, ('independent', 'shared')):
        rows = [[s[stage, p, policy] for s, _ in runs] for p in POWERS]
        for k in METRICS:
            one, half = np.array([[float(r[k]) for r in block] for block in rows])
            diff = half-one
            # Counts give the direction, even for metrics without a preferred sign.
            yield dict(n=n, noise=noise, stage=stage, policy=policy, metric=k,
                       seeds=len(runs), one=one.mean(), half=half.mean(), delta=diff.mean(),
                       diff_sd=diff.std(ddof=1), half_higher=sum(diff > 0),
                       half_lower=sum(diff < 0), ties=sum(diff == 0))


def audit(folder, replay=False):
    def blocks(name):
        rows = {}
        for r in read(folder/f'{name}.csv'):
            key = int(r['n']), float(r['noise']), int(r['seed'])
            rows.setdefault(key, []).append(r)
        check(rows.keys() == set(product(SIZES, NOISE, SEEDS)), 'Wrong splits')
        return rows

    trials, tests = blocks('trials'), blocks('tests')
    results, diagnostics = [], []
    for n, noise in product(SIZES, NOISE):
        runs = []
        for seed in SEEDS:
            key = n, noise, seed
            block = trials[key], tests[key]
            runs.append(verify(*block))
            if replay and seed == SEEDS[0]:
                for live, saved in zip(run(*key), block, strict=True):
                    check([{k: str(v) for k, v in r.items()} for r in live] == saved,
                          f'Replay mismatch for {key}')
        results.extend(summary(n, noise, runs))
        controls = {k: np.mean([float(next(iter(s.values()))[k]) for s, _ in runs])
                    for k in ('cross', 'ridge', 'warm')}
        for p in POWERS:
            before, merged, final = np.array(
                [losses[p, f] for _, losses in runs for f in STRENGTHS]).T
            diagnostics.append(dict(n=n, noise=noise, p=p, fits=len(before), **controls,
                                    merges=sum(merged < before), pruning=sum(final < merged),
                                    reduced=sum(final < before), ratio=np.mean(final/before)))
    save(folder/'summary.csv', results)
    save(folder/'diagnostics.csv', diagnostics)
    print('Replay passed.' if replay else 'Audit passed.')


def small():
    n, noise, seed = 30, .15, 1600000
    x, y, region, truth = samples(seed, noise)
    perfect = recovery(truth[:, :n], region[:n], truth[:, :n])
    check(perfect['ari'] == perfect['f1'] == 1 and perfect['rel_error'] == 0,
          'Incorrect perfect recovery')
    x0 = x[:n]
    g = Graph([x0]*3, list(y[:n].T), 'MMTPL')
    cfg = Params(.5, 0., 1., 1., 1., .01)
    pair = warm(g, cfg)
    original = tuple(v.copy() for v in pair)
    for graph in (g, g.with_power(.5)):
        result, (merged, final) = polish(graph, pair, cfg)
        check(objective(graph, *result, cfg)[0] == final <= merged
              <= objective(graph, *pair, cfg)[0], 'Loss guard failed')
        for v, ref in zip(pair, original, strict=True):
            np.testing.assert_array_equal(v, ref)
    log, tests = assess(n, noise, seed, x, y, region, truth)
    verify(log, tests)
    y[400:] += 100
    altered, scores = assess(n, noise, seed, x, y, np.roll(region, 1), -truth)
    check(log == altered and all(a['strength'] == b['strength'] and b['rmse'] > a['rmse']+90
                                 for a, b in zip(tests, scores, strict=True)),
          'Test or recovery labels affect choices')
    for edit in (dict(history='1 2'), dict(final=np.inf), dict(fusion=0.), dict(scaled=np.nan)):
        with np.testing.assert_raises(ValueError):
            verify([dict(log[0], **edit), *log[1:]], tests)
    for edit in (dict(strength=0.), dict(f1=.12345), dict(ari=np.nan)):
        with np.testing.assert_raises(ValueError):
            verify(log, [dict(tests[0], **edit), *tests[1:]])
    print('Recovery, descent, isolation and audit rejection checks passed.')


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    for action in ('run', 'audit', 'replay', 'check'):
        mode.add_argument('--'+action, action='store_true')
    parser.add_argument('--out', type=Path, default=Path('results/structure16'))
    args = parser.parse_args()
    if args.run:
        experiment(args.out)
    elif args.check:
        small()
    else:
        audit(args.out, args.replay)
