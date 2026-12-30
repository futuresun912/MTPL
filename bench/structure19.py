"""Multivariate regional proposals for aligned MMTPL tasks. See structure19.md."""
from argparse import ArgumentParser
from dataclasses import dataclass
from itertools import product
from pathlib import Path

import numpy as np
from sklearn.tree import DecisionTreeRegressor

import structure16 as base
import structure17 as regional
import structure18 as linear
from audit_tuning import check, read
from fast_models import Graph, parameters, queries
from tune import save

SEEDS = range(1940270, 1940290)
SHAPES = ('sectors', 'bands', 'oblique')
NOISE = .30
ARMS = ('v17', 'projected', 'adaptive')


@dataclass
class Partition:
    """Tree routing in transformed coordinates. Leaf coefficients use raw inputs."""
    center: np.ndarray
    basis: np.ndarray
    tree: DecisionTreeRegressor | None = None
    axis: np.ndarray | None = None

    def transform(self, x):
        if self.axis is not None:
            return x @ self.axis[:, None]
        z = x - self.center
        scores = z @ self.basis.T
        blocks = [z, scores]
        # Any homogeneous quadratic in a two-dimensional plane is a linear
        # combination of the radial term and these two angular terms.
        if scores.shape[1] >= 2:
            a, b = scores[:, 0], scores[:, 1]
            angles = np.arange(45) * np.pi / 45
            directions = np.vstack((np.cos(angles), np.sin(angles)))
            angular = np.column_stack((a*a - b*b, 2*a*b))
            blocks.extend([scores[:, :2] @ directions, angular @ directions])
        blocks.append(np.cumsum(scores**2, axis=1))
        result = np.hstack(blocks)
        check(np.isfinite(result).all(), 'Invalid transformed features')
        return result

    def apply(self, x):
        return np.zeros(len(x), int) if self.tree is None else self.tree.apply(self.transform(x))


def proposal(g, warm, previous):
    """Grow a shared tree on training residuals, then refit sparse task slopes."""
    x, y = g.xs[0], np.asarray(g.ys).T
    n = len(x)
    z = x[:, :-1]
    center = z.mean(axis=0)
    basis = np.linalg.svd(z-center, full_matrices=False)[2]
    predictors = Partition(center, basis).transform(z)
    residual = y - z @ warm[g.start, :-1].T
    prior, axis = previous
    previous_tree = Partition(center, basis, prior, axis.copy())
    labels = np.unique(previous_tree.apply(z), return_inverse=True)[1]
    best = regional.refit(x, y, labels)
    selected = previous_tree
    for k in range(2, int(np.sqrt(n))+1):
        tree = DecisionTreeRegressor(max_leaf_nodes=k, min_samples_leaf=max(2, int(np.log(n))),
                                     random_state=0)
        leaves = tree.fit(predictors, residual).apply(predictors)
        unique, labels = np.unique(leaves, return_inverse=True)
        if len(unique) < k:
            break
        trial = regional.refit(x, y, labels)
        if trial[0] < best[0]:
            best, selected = trial, Partition(center, basis, tree)
    _, slopes, offsets = best
    a = np.column_stack((slopes.T, np.maximum(offsets.std(axis=0), .01)))
    b = np.zeros((g.T+g.n, g.d))
    b[:g.T, :-1] = np.any(slopes != 0., axis=1)
    b[g.T:, -1] = (offsets/a[:, -1]).T.ravel()
    return (a, b), selected


def generate(seed, shape):
    """Only this generator knows which coordinates have zero slope."""
    if shape == 'oblique':
        return linear.generate(seed, NOISE, shape)
    x, y, _, theta = base.samples(seed, NOISE)
    eps = y - np.einsum('nd,tnd->nt', x, theta)
    rng = np.random.default_rng(seed + 50000)
    cols = np.flatnonzero(~np.any(theta[:, :, :-1] != 0., axis=(0, 1)))
    u, v = rng.uniform(-3., 3., (2, len(x)))
    x[:, cols[0]], x[:, cols[1]] = u, v
    rotation = np.linalg.qr(rng.normal(size=(len(cols), len(cols))))[0]
    x[:, cols] = x[:, cols] @ rotation
    if shape == 'sectors':
        region = 2*(u > 0).astype(int) + (v > 0)
    else:
        check(shape == 'bands', 'Unrecognized design')
        region = np.digitize(np.hypot(u, v), [1.6, 2.3, 2.9])
    theta[:, :, -1] = np.outer([1., -.8, 1.2], np.array([-.8, .4, 1.6, -1.2])[region])
    return x, np.einsum('nd,tnd->nt', x, theta)+eps, region, theta


def train(x, y, vx, vy, *, controls=False):
    """Share the exact v16 references across all objective-guarded proposals."""
    x, y, vx, vy = map(np.asarray, (x, y, vx, vy))
    check(x.ndim == y.ndim == vx.ndim == vy.ndim == 2 and x.shape[1] == vx.shape[1]
          and x.shape[1] >= 2 and y.shape == (len(x), 3) and vy.shape == (len(vx), 3)
          and len(x) >= 7 and len(vx) >= 2 and np.all(x[:, -1] == 1.)
          and np.all(vx[:, -1] == 1.) and all(t.dtype.kind in 'iuf' and np.isfinite(t).all()
                                             for t in (x, y, vx, vy)),
          'Expected aligned, finite data with three tasks and a final intercept')
    x, y, vx, vy = (t.astype(float, copy=False) for t in (x, y, vx, vy))
    check(np.any(y != y.flat[0]), 'Constant responses do not define the fusion scale')
    g, trace, models, (_, warm) = base.train(x, y, vx, vy)
    q = queries(g, [vx]*g.T)
    reference, polished = [], {}
    for (p, f), r in trace.items():
        theta = models['polished', p, f]
        polished[p, f, 'v16'] = theta
        reference.append(dict(p=p, strength=f, stage='v16', fusion=r['fusion'],
                              energy=r['energy'], norm=r['norm'], reference=r['final'],
                              loss=r['final'], alpha=1., accepted=1,
                              **regional.validation(theta, g, q, vy)))
    fits = {}
    one, single, axis = linear.proposal(g, warm)
    if controls:
        fits['v17'] = regional.propose(g, warm)
        fits['projected'] = one, single
    fits['adaptive'] = proposal(g, warm, (single, axis))
    results = {}
    for arm, (pair, tree) in fits.items():
        rows, collection = linear.replace_regions(g, reference, polished, pair, vx, vy)
        key = linear.choose(rows)
        results[arm] = rows, key, collection[key], parameters(g, *pair), tree
    return g, axis, results


@dataclass
class Model:
    """Keep coefficients per leaf, or the original graph for a v16 fallback."""
    theta: np.ndarray
    partition: Partition | None = None
    leaf_ids: np.ndarray | None = None
    graph: Graph | None = None


def compact(g, key, theta, partition):
    if key[-1] == 'v16':
        return Model(theta, graph=g)
    leaves = partition.apply(g.xs[0][:, :-1])
    ids, first, index = np.unique(leaves, return_index=True, return_inverse=True)
    rows = theta.reshape(g.T, -1, g.d)
    selected = rows[:, first].copy()
    check(np.array_equal(rows, selected[:, index]), 'Coefficients differ inside a leaf')
    return Model(selected, partition, ids)


def fit(x, y, vx, vy):
    """Fit the adaptive arm. Regional solutions need no training rows at inference."""
    g, _, result = train(x, y, vx, vy)
    _, key, theta, _, tree = result['adaptive']
    return compact(g, key, theta, tree)


def predict(model, z):
    """Route each query into the selected region, or use standard MMTPL neighbors."""
    z = np.asarray(z)
    check(z.ndim == 2 and len(z) and z.shape[1] == model.theta.shape[-1]
          and z.dtype.kind in 'iuf' and np.isfinite(z).all()
          and np.all(z[:, -1] == 1.), 'Expected finite queries with an intercept')
    z = z.astype(float, copy=False)
    if model.graph is not None:
        return linear.predict((model.graph, None, model.theta), z)
    leaves = model.partition.apply(z[:, :-1])
    owners = np.searchsorted(model.leaf_ids, leaves)
    return np.einsum('tnd,nd->nt', model.theta[:, owners], z)


def run(n, seed, shape, data=None):
    x, y, region, truth = generate(seed, shape) if data is None else data
    g, axis, fitted = train(x[:n], y[:n], x[200:400], y[200:400], controls=True)
    z, target = x[400:], y[400:]
    q, projected = queries(g, [z]*g.T), linear.project(g, z, axis)

    def loss(pred):
        return np.sqrt(np.mean((pred-target)**2, axis=0)).mean()

    trials, tests = [], []
    for arm, (rows, key, theta, raw, tree) in fitted.items():
        p, f, stage = key
        meta = dict(n=n, noise=NOISE, seed=seed, shape=shape, arm=arm)
        trials.extend(dict(**meta, **r) for r in rows)
        feature = axis if arm == 'projected' else None
        direct = loss(linear.direct(g, z, raw, tree, feature))
        original = base.rmse(theta, q, target)
        leaf = original if stage == 'v16' else loss(linear.direct(g, z, theta, tree, feature))
        scores = base.recovery(theta, region[:n], truth[:, :n])
        source = arm
        if arm == 'adaptive':
            pred = predict(compact(g, key, theta, tree), z)
            check(np.isclose(loss(pred), leaf, rtol=1e-13), 'Routing changed the score')
            source = 'quadratic' if tree.axis is None else 'projected'
        tests.append(dict(**meta, p=p, strength=f, stage=stage, source=source,
                          **scores, rmse=original, lookup=base.rmse(theta, projected, target),
                          direct=direct, leaf=leaf))
    return trials, tests


def experiment(folder, n):
    folder.mkdir(exist_ok=True, parents=True)
    files = linear.paths(folder, n)
    check(not any(p.exists() for p in files), 'Use a fresh results directory')
    trials, tests = [], []
    for seed, shape in product(SEEDS, SHAPES):
        rows, scores = run(n, seed, shape)
        trials.extend(rows)
        tests.extend(scores)
        if shape == SHAPES[-1]:
            print(n, seed, 'complete', flush=True)
    save(files[0], trials)
    save(files[1], tests)


def verify(trials, tests):
    """Reuse v18's two-arm guard and frozen-choice audit for each new partition."""
    width = len(base.POWERS) * len(base.STRENGTHS) * len(regional.STAGES)
    check(len(trials) == width*len(ARMS) and len(tests) == len(ARMS), 'Missing results')
    for index, arm in enumerate(ARMS):
        block = trials[index*width:(index+1)*width]
        row = tests[index]
        check(all(r['arm'] == arm for r in [*block, row]), 'Unexpected arm order')
        if index:
            # The old verifier expects the challenger in the slot called "projected".
            linear.verify(trials[:width] + [dict(t, arm='projected') for t in block],
                          [tests[0], dict(row, arm='projected')])
        allowed = ('projected', 'quadratic') if arm == 'adaptive' else (arm,)
        check(row['source'] in allowed and 0 <= float(row['leaf']) < np.inf,
              'Invalid routing or loss')
        if row['stage'] == 'v16':
            check(row['leaf'] == row['rmse'], 'Routed a nonregional fit')
        elif row['stage'] == 'regions':
            check(np.isclose(float(row['leaf']), float(row['direct']), rtol=1e-12, atol=1e-12),
                  'Column balancing changed direct predictions')
        if arm == 'adaptive' and row['source'] == 'projected':
            for alt, control in zip([*block, row], [*trials[width:2*width], tests[1]], strict=True):
                check(dict(alt, arm='projected') == control, 'Changed one-dimensional fallback')


def summaries(n, shape, scores):
    """Reference each fitted model to the v18 fit with the same query rule."""
    def vector(arm, metric):
        return np.array([float(r[metric]) for r in scores if r['arm'] == arm])

    for arm in ARMS:
        subset = [row for row in scores if row['arm'] == arm]
        check([int(r['seed']) for r in subset] == list(SEEDS), 'Incomplete pairing')
        for metric in (*base.METRICS, 'lookup', 'leaf', 'direct'):
            values = vector(arm, metric)
            delta = values - vector('projected', metric)
            comparison = {}
            for target, baseline in [('lookup', 'projected'), ('direct', arm)]:
                gap = values - vector(baseline, target)
                comparison['vs_'+target] = gap.mean() if metric == 'leaf' else ''
                comparison['wins_'+target] = int(sum(gap < 0)) if metric == 'leaf' else ''
            yield dict(n=n, shape=shape, arm=arm, metric=metric, seeds=len(values),
                       mean=values.mean(), sd=values.std(ddof=1), delta=delta.mean(),
                       paired_sd=delta.std(ddof=1), higher=sum(delta > 0),
                       lower=sum(delta < 0), ties=sum(delta == 0),
                       expanded=sum(r['source'] == 'quadratic' for r in subset),
                       regional=sum(r['stage'] != 'v16' for r in subset), **comparison)


def audit(folder, replay=False, create=False):
    summary = []
    for n in base.SIZES:
        trials, tests = map(read, linear.paths(folder, n))
        grid = list(product(SEEDS, SHAPES))
        width = len(ARMS)*len(base.POWERS)*len(base.STRENGTHS)*len(regional.STAGES)
        check(len(trials) == len(grid)*width and len(tests) == len(grid)*len(ARMS), 'Missing logs')
        for j, (seed, shape) in enumerate(grid):
            rows = trials[j*width:(j+1)*width]
            scores = tests[j*len(ARMS):(j+1)*len(ARMS)]
            for r in [*rows, *scores]:
                check((int(r['n']), int(r['seed']), float(r['noise']), r['shape']) ==
                      (n, seed, NOISE, shape), 'Split mismatch')
            verify(rows, scores)
            if replay and seed == SEEDS[0]:
                raw, test = run(n, seed, shape)
                check(rows == regional.strings(raw) and scores == regional.strings(test),
                      'Replay mismatch')
        for shape in SHAPES:
            summary.extend(summaries(n, shape, [r for r in tests if r['shape'] == shape]))
    regional.check_summary(folder, 'summary.csv', summary, create)
    print('Checked three partitions, paired guards, routing and frozen choices.')
    if replay:
        print('Replayed first seed across all six size and geometry combinations.')


def small():
    """Check v18 parity, direct use, test isolation and corruption rejection."""
    n, seed, shape = 40, 1900000, 'sectors'
    data = x, y, labels, truth = generate(seed, shape)
    rows, scores = run(n, seed, shape, data)
    verify(rows, scores)
    old_rows, old_scores = linear.run(n, NOISE, seed, shape, data)
    check(rows[:len(old_rows)] == old_rows, 'Changed v18 candidates')
    for new, old in zip(scores[:2], old_scores, strict=True):
        check(all(new[k] == v for k, v in old.items()), 'Changed matched control')
    model = fit(x[:n], y[:n], x[200:400], y[200:400])
    pred = predict(model, x[400:])
    score = np.sqrt(np.mean((pred-y[400:])**2, axis=0)).mean()
    np.testing.assert_allclose(score, scores[-1]['leaf'], rtol=1e-13)
    np.testing.assert_allclose(pred[:5], predict(model, x[400:405]), rtol=1e-13)
    with np.testing.assert_raises(ValueError):
        predict(model, x[:, :-1])
    with np.testing.assert_raises(ValueError):
        fit(x[:n], np.zeros_like(y[:n]), x[200:400], y[200:400])
    with np.testing.assert_raises(ValueError):
        predict(model, x[400:].astype(complex))
    if model.graph is None:
        check(len(model.leaf_ids) <= int(np.sqrt(n)), 'Too many stored coefficients')
    y[400:] += 100.
    other, changed = run(n, seed, shape, (x, y, np.roll(labels, 4), -truth))
    check(rows == other and all(after[k] > before[k]+90.
                                for before, after in zip(scores, changed, strict=True)
                                for k in ('rmse', 'leaf', 'direct', 'lookup')), 'Test leakage')
    for change in (dict(loss=np.inf), dict(fusion=0.), dict(stage='invalid')):
        with np.testing.assert_raises(ValueError):
            verify([*rows[:-1], dict(rows[-1], **change)], scores)
    for change in (dict(leaf=-1.), dict(p=0.), dict(source='v17')):
        with np.testing.assert_raises(ValueError):
            verify(rows, [*scores[:-1], dict(scores[-1], **change)])
    print('Matched v18, checked direct use, target isolation and invalid logs.')


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--run', type=int, choices=base.SIZES)
    for name in ('check', 'audit', 'replay', 'summarize'):
        mode.add_argument('--'+name, action='store_true')
    parser.add_argument('--out', type=Path, default=Path('results/structure19'))
    args = parser.parse_args()
    if args.run:
        experiment(args.out, args.run)
    elif args.check:
        small()
    else:
        audit(args.out, args.replay, args.summarize)
