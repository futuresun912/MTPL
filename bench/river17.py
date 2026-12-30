"""RF1 residual shrinkage with held-out calibration. See river17.md."""
from argparse import ArgumentParser
from dataclasses import dataclass
from pathlib import Path

import numpy as np

import joint16
from audit_tuning import check, read
from fast_models import metrics, native_predict, neighbors, queries
from half_pair import prepare
from joint16 import KEYS, SIZES, data, strings
from river15 import indices
from tune import save

SEEDS = range(1720270, 1720290)
FRESH = range(1721270, 1721290)
BATCHES = {'primary': SEEDS, 'followup': FRESH, 'stress': FRESH}
RAW = ('warm', 'proposal', *joint16.ARMS)
SOURCES = ('proposal', 'folded', 'weber', 'joint')
EXTRA = ('persistence', 'pooled', 'fixed', *(a+'_adaptive' for a in SOURCES))
GUARDED = ('joint', 'joint_adaptive', 'folded_adaptive')


def pool(theta, train, z, means, sd, edges):
    """Pool all tied five-neighbor forecasts and quantify disagreement."""
    i, j, dist = edges
    begin = np.r_[0, np.flatnonzero(np.diff(i))+1]
    minimum = np.minimum.reduceat(dist, begin)
    # Limit as distance goes to zero. Share exact matches uniformly.
    relative = np.divide(minimum[i], dist, out=np.ones_like(dist), where=dist > 0)
    w = relative**4
    w /= np.add.reduceat(w, begin)[i]
    slopes = theta.reshape(len(means), len(train), z.shape[1])
    values = np.einsum('id,tid->it', z[i], slopes[:, j])
    avg = np.add.reduceat(values*w[:, None], begin, axis=0)
    spread = np.mean(((values-avg[i])/sd)**2, axis=1)
    risk = .5*((minimum/4)**2 + np.add.reduceat(w*spread, begin))
    return avg+means, (risk/(1.+risk))[:, None]


def coefficient(cross, energy, sd):
    """One bounded regularized least-squares coefficient per gauge."""
    ridge = 5.*sd**2
    return np.clip((cross+.5*ridge)/(energy+ridge), 0., 1.)


@dataclass
class Predictor:
    train: np.ndarray
    means: np.ndarray
    sd: np.ndarray
    theta: np.ndarray
    alpha: np.ndarray
    quantiles: np.ndarray

    def protect(self, pred, current):
        """Replace only forecasts beyond an expanded training envelope."""
        low, center, high = self.quantiles
        width = np.maximum(high-low, 1e-5)
        lo, hi = low-width, high+width
        anchor = np.where((current < lo) | (current > hi), center, current)
        return np.where((pred < lo) | (pred > hi), anchor, pred)

    def predict(self, z, current, *, guard=False):
        """Use standardized queries with intercept and raw contemporaneous gauges."""
        check(z.shape == (len(z), self.train.shape[1]) and len(z) > 0
              and current.shape == (len(z), len(self.means))
              and np.all(z[:, -1] == 1.) and np.isfinite(z).all()
              and np.isfinite(current).all(), 'Invalid RF1 queries')
        edges = neighbors(self.train, z)
        base, risk = pool(self.theta, self.train, z, self.means, self.sd, edges)
        forecast = base-self.alpha*risk*(base-current)
        return self.protect(forecast, current) if guard else forecast


def estimates(g, block, means, sd, models, controls, *, validation=False):
    """Share neighbor lookup and reuse the joint risk in the Weber control."""
    z = block[0]
    edges = neighbors(g.xs[0], z)
    pooled = {a: pool(models[a], g.xs[0], z, means, sd, edges)
              for a in (('proposal', 'folded', 'joint') if controls else ('joint',))}
    usual = {}
    if controls:
        q = queries(g, block)
        usual = {a: native_predict(theta, q).reshape(g.T, -1).T+means
                 for a, theta in models.items() if not validation or a == 'joint'}
        pooled['weber'] = usual['joint'], pooled['joint'][1]
    return pooled, usual


def fit(g, val, truth, means, train_current, val_current, *, controls=False):
    """Calibrate the v16 predictor with validation data only."""
    check(g.method == 'MMTPL' and g.p == 1. and g.T == 8 and g.d == 65
          and all(np.array_equal(g.xs[0], t) for t in g.xs)
          and len(val) == g.T and all(np.array_equal(val[0], t) for t in val)
          and np.asarray(truth).shape == (g.T, len(val[0]))
          and np.isfinite(truth).all() and np.isfinite(val[0]).all()
          and train_current.shape == (len(g.xs[0]), g.T)
          and val_current.shape == (len(val[0]), g.T)
          and np.isfinite(train_current).all() and np.isfinite(val_current).all(),
          'Expected shared RF1 designs and aligned current readings')
    trials, models = joint16.train(g, val, truth, means, controls=controls)
    levels = np.column_stack(g.ys)+means
    sd = np.maximum((levels-train_current).std(axis=0), 1e-5)
    pooled, _ = estimates(g, val, means, sd, models, controls, validation=True)
    rows, weights = [], {}
    for arm in (SOURCES if controls else ('joint',)):
        base, risk = pooled[arm]
        delta = risk*(base-val_current)
        cross = np.sum(delta*(base-np.asarray(truth).T), axis=0)
        energy = np.sum(delta**2, axis=0)
        weights[arm] = coefficient(cross, energy, sd)
        if controls:
            rows.extend(dict(source=arm, gauge=k, sd=sd[k], cross=cross[k],
                             energy=energy[k], alpha=weights[arm][k]) for k in range(g.T))
    quantiles = np.quantile(levels, [.01, .5, .99], axis=0)
    predictor = Predictor(g.xs[0], means, sd, models['joint'], weights['joint'], quantiles)
    if controls:
        return predictor, models, weights, trials, rows
    return predictor


def run(x, y, size, seed, batch='primary'):
    check(batch in BATCHES, 'Unknown split')
    tr, va, te = indices(len(x), str(size), seed)
    if batch == 'stress':
        y = y.copy()
        k = seed % 8
        y[tr[0], k] += 50.*y[tr, k].std()
    g, val, truth, test, targets, means = prepare(x, y, 'RF1', tr, va, te)
    result = fit(g, val, truth, means, x[tr, :8], x[va, :8], controls=True)
    fitted, models, weights, trials, rows = result
    pooled, predictions = estimates(g, test, means, fitted.sd, models, True)
    now = x[te, :8]
    base, risk = pooled['joint']
    predictions.update(persistence=now, pooled=base, fixed=base-.5*risk*(base-now))
    for a in SOURCES:
        center, risk = pooled[a]
        predictions[a+'_adaptive'] = center-weights[a]*risk*(center-now)
    meta = dict(size=size, seed=seed, p=g.p)
    guard = []
    for arm in GUARDED:
        pred = predictions[arm]
        protected = fitted.protect(pred, now)
        for use, value in enumerate((pred, protected)):
            scores = metrics(targets, value.T.ravel())
            check(scores.pop('undefined') == 0, 'Undefined NMSE')
            guard.append(dict(**meta, batch=batch, arm=arm, guard=use,
                              changed=np.count_nonzero(value != pred), **scores))
    tests = []
    for a in (*RAW, *EXTRA):
        scores = metrics(targets, predictions[a].T.ravel())
        check(scores.pop('undefined') == 0, 'Undefined random-holdout NMSE')
        v = [r['validation'] for r in trials if r['arm'] == a]
        tests.append(dict(**meta, arm=a, trial=int(np.argmin(v)) if v else -1, **scores))
    return ([dict(batch=batch, **meta, **r) for r in trials],
            [dict(batch=batch, **meta, **r) for r in rows],
            [dict(batch=batch, **r) for r in tests], guard)


def files(folder, size):
    return [folder/f'{size}_{tag}.csv' for tag in ('trials', 'calibration', 'tests', 'guard')]


def experiment(folder, cache, size):
    folder.mkdir(parents=True, exist_ok=True)
    paths = files(folder, size)
    check(not any(path.exists() for path in paths), 'Use a new result directory')
    source = data('RF1', cache)
    tables = ([], [], [], [])
    for batch, seeds in BATCHES.items():
        for seed in seeds:
            blocks = run(*source, size, seed, batch)
            for dest, rows in zip(tables, blocks, strict=True):
                dest.extend(rows)
            print(size, batch, seed, flush=True)
    for path, rows in zip(paths, tables, strict=True):
        save(path, rows)


def validate(trials, calibration, tests, guard):
    """Check v16 controls, the fitted shrinkage rule and test coverage."""
    joint16.validate(trials, tests[:len(RAW)])
    check([r['arm'] for r in tests] == [*RAW, *EXTRA], 'Missing test arm')
    for row in tests[len(RAW):]:
        check(int(row['trial']) == -1 and all(0 <= float(row[k]) < np.inf for k in KEYS),
              'Invalid extension score')
    check([(r['source'], int(r['gauge'])) for r in calibration] ==
          [(a, t) for a in SOURCES for t in range(8)], 'Wrong calibration coverage')
    for r in calibration:
        sd, cross, energy, alpha = (float(r[k]) for k in ('sd', 'cross', 'energy', 'alpha'))
        check(np.isfinite([sd, cross, energy, alpha]).all() and
              sd == float(calibration[int(r['gauge'])]['sd']) and sd >= 1e-5
              and energy >= 0 and (energy > 0 or cross == 0) and 0 <= alpha <= 1,
              'Invalid calibration statistics')
        check(np.isclose(alpha, coefficient(cross, energy, sd), atol=1e-14, rtol=1e-14),
              'Wrong shrinkage coefficient')


    check([(r['arm'], int(r['guard'])) for r in guard] ==
          [(a, use) for a in GUARDED for use in (0, 1)], 'Guard coverage')
    for r in guard:
        count = int(r['changed'])
        check(0 <= count <= 1600 and all(0 <= float(r[k]) < np.inf for k in KEYS),
              'Invalid guarded score')
        if not int(r['guard']):
            check(count == 0, 'Unguarded predictions changed')
        if count == 0:
            ref = next(t for t in tests if t['arm'] == r['arm'])
            check(all(r[k] == ref[k] for k in KEYS), 'Inconsistent guard baseline')


def summarize(batch, n, tests, guard):
    for k in KEYS:
        values = {a: np.array([float(r[k]) for r in tests if r['arm'] == a])
                  for a in (*RAW, *EXTRA)}
        for a in GUARDED:
            values[a+'_guard'] = np.array([float(r[k]) for r in guard
                                           if r['arm'] == a and int(r['guard'])])
        for reference in ('joint_adaptive', 'joint_adaptive_guard'):
            for arm, v in values.items():
                delta = values[reference]-v
                loo = (delta.sum()-delta)/(len(delta)-1)
                yield dict(batch=batch, size=n, reference=reference, metric=k,
                           arm=arm, repeats=len(v), mean=v.mean(), sd=v.std(ddof=1),
                           median=np.median(v), reference_minus_arm=delta.mean(),
                           paired_sd=delta.std(ddof=1), median_delta=np.median(delta),
                           loo_min=loo.min(), loo_max=loo.max(), wins=np.sum(delta < 0),
                           ties=np.sum(delta == 0))


def audit(folder, cache, replay=False, create=False):
    """Replay first seed per batch and size. Other checks are offline."""
    source = data('RF1', cache) if replay else None
    summary = []
    counts = (len(joint16.ARMS)*len(joint16.STRENGTHS), len(SOURCES)*8,
              len(RAW)+len(EXTRA), len(GUARDED)*2)
    for n in SIZES:
        tables = [read(path) for path in files(folder, n)]
        for table, count in zip(tables, counts, strict=True):
            check([(r['batch'], int(r['size']), int(r['seed']), float(r['p'])) for r in table]
                  == [(b, n, s, 1.) for b, seeds in BATCHES.items()
                      for s in seeds for _ in range(count)], 'Invalid split log')
        for batch, seeds in BATCHES.items():
            block = [[r for r in t if r['batch'] == batch] for t in tables]
            for seed in seeds:
                rows = [[r for r in t if int(r['seed']) == seed] for t in block]
                validate(*rows)
                if replay and seed == seeds[0]:
                    actual = run(*source, n, seed, batch)
                    check([strings(t) for t in actual] == rows, 'Replay mismatch')
            summary.extend(summarize(batch, n, *block[2:]))
    path = folder/'summary.csv'
    if create:
        check(not path.exists(), 'Summary already exists')
        save(path, summary)
    check(read(path) == strings(summary), 'Summary mismatch')
    print('RF1 calibration replay passed' if replay else 'RF1 calibration audit passed')


def small():
    """Check held-out isolation, direct prediction, exact ties and malformed logs."""
    rng = np.random.default_rng(172)
    x, y = rng.normal(size=(424, 64)), rng.normal(size=(424, 8))
    n, seed = 24, SEEDS[0]
    tr, va, te = indices(len(x), str(n), seed)
    x[tr[:7]] = x[te[0]]
    g, val, truth, test, targets, means = prepare(x, y, 'RF1', tr, va, te)
    single = fit(g, val, truth, means, x[tr, :8], x[va, :8])
    scores = metrics(targets, single.predict(test[0], x[te, :8]).T.ravel())
    trials, rows, tests, guard = run(x, y, n, seed)
    validate(trials, rows, tests, guard)
    check(all(scores[k] == tests[-1][k] for k in KEYS), 'Direct path disagreement')
    guarded = metrics(targets, single.predict(test[0], x[te, :8], guard=True).T.ravel())
    check(all(guarded[k] == guard[3][k] for k in KEYS), 'Guarded path disagreement')
    q50 = single.quantiles[1]
    np.testing.assert_array_equal(single.protect(q50 + 1e4, q50 - 1e4), q50)
    y[te] += 100.
    other, changed, answers, _ = run(x, y, n, seed)
    check((trials, rows) == (other, changed)
          and all(b['rmse'] > a['rmse']+90 for a, b in zip(tests, answers, strict=True)),
          'Held-out response leaked')
    # Seven zero-distance rows share equal weights. Other rows get none.
    z = test[0][:1]
    theta = np.zeros((g.n, g.d))
    theta[:, -1] = np.tile(np.arange(n), g.T)
    pred, _ = pool(theta, g.xs[0], z, means, single.sd, neighbors(g.xs[0], z))
    np.testing.assert_allclose(pred[0], means+3.)
    for edit in (dict(energy=-1.), dict(alpha=-1.), dict(cross=np.nan), dict(gauge=0)):
        with np.testing.assert_raises(ValueError):
            validate(trials, [*rows[:-1], dict(rows[-1], **edit)], tests, guard)
    with np.testing.assert_raises(ValueError):
        validate(trials, rows, tests[:-1], guard)
    print('RF1 calibration, isolation, ties, direct prediction and audit checks passed')


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=Path('results/river17'))
    parser.add_argument('--cache', default='.cache')
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--run', type=int, choices=SIZES)
    for action in ('summarize', 'audit', 'check', 'replay'):
        mode.add_argument('--'+action, action='store_true')
    args = parser.parse_args()
    if args.run:
        experiment(args.out, args.cache, args.run)
    elif args.check:
        small()
    else:
        audit(args.out, args.cache, args.replay, args.summarize)
