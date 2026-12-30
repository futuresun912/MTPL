"""Small-sample RF1 with a persistence offset and lag-aligned prediction. See river19.md."""
from argparse import ArgumentParser
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.spatial.distance import cdist

import damping16
import half18
from ordered17 import windows
from audit_tuning import check, read
from fast_models import Graph, fit, metrics, native_predict, parameters, queries
from half18 import KEYS, SIZES, STRENGTHS, data, history, sequence, strings
from power9 import BASE
from river15 import indices
from tune import save

SEEDS = range(1930270, 1930290)
LAGS = np.array([0, 6, 12, 18, 24, 36, 48, 60])
POWERS = {'one': 1., 'half': .5}
GRID = [('warm', -1)] + [(a, j) for a in POWERS for j in range(len(STRENGTHS))]
TAGS = ('v18_reference', 'v18_trials', 'v18_tests', 'trials', 'tests')


def validate(x, y=None):
    check(x.ndim == 2 and len(x) > 0 and x.shape[1] == 64 and np.isfinite(x).all(),
          'Expected a finite RF1 matrix in lag-major order')
    if y is not None:
        check(y.shape == (len(x), 8) and np.isfinite(y).all(), 'Unaligned RF1 levels')


def kernel(z, train):
    return np.exp(-(cdist(z, train)/8)**1.5)


def alignment(z, train):
    """Register past input blocks only. Never use row numbers or output values."""
    a, b = z[:, :-1].reshape(-1, 8, 8), train[:, :-1].reshape(-1, 8, 8)
    best = np.full((len(a), len(b)), np.inf)
    risk = np.full_like(best, np.inf)
    for shift in range(-24, 25, 6):
        i, j = np.where(LAGS[:, None]-LAGS[None, :] == shift)
        dist = cdist(a[:, i].reshape(len(a), -1), b[:, j].reshape(len(b), -1),
                     'sqeuclidean')/(8*len(i))
        np.minimum(best, dist+(.05*shift/24)**2, out=best)
        np.minimum(risk, dist/.125**2+(.6*shift/24)**2, out=risk)
    w = (best+1e-4)**-2.5
    return w/w.sum(axis=1, keepdims=True), np.exp(-risk.min(axis=1, keepdims=True))


@dataclass
class Design:
    center: np.ndarray
    scale: np.ndarray
    train: np.ndarray
    current: np.ndarray
    slopes: np.ndarray
    chol: tuple

    @staticmethod
    def transform(x, center, scale):
        validate(x)
        standardized = (x.reshape(-1, 8)-center)/scale
        current = np.where(np.abs(standardized[::8]) > 8, center, x[:, :8])
        return np.column_stack((np.clip(standardized, -6., 6.).reshape(-1, 64),
                                np.ones(len(x)))), current

    def query(self, x):
        z, current = self.transform(x, self.center, self.scale)
        weights = cho_solve(self.chol, kernel(z, self.train).T).T
        return z, current, weights, *alignment(z, self.train)

    def predict(self, theta, query):
        """Evaluate the same fitted coefficients before and after alignment."""
        z, current, weights, w, alpha = query
        rows = theta.reshape(8, len(self.train), 65)
        residual = rows-self.slopes.T[:, None, :]
        correction = np.einsum('qi,tid,qd->qt', weights, residual, z, optimize=True)
        plain = current + (z@self.slopes + correction)*self.scale
        fitted = self.current + np.einsum('nd,tnd->nt', self.train, rows)*self.scale
        return plain, plain+alpha*(w@fitted-plain)


def initialize(x, y):
    """Fit kernel plus linear ridge to increments and refactor at training centers."""
    validate(x, y)
    check(len(x) >= 7, 'Need at least seven RF1 training rows')
    low, center, high = np.quantile(x.reshape(-1, 8), [.05, .5, .95], axis=0)
    scale = np.maximum((high-low)/3, 1e-5)
    z, current = Design.transform(x, center, scale)
    response = (y-current)/scale
    g = Graph([z]*8, list(response.T), 'MMTPL')
    gram = kernel(z, z)+.001*np.eye(len(x))
    m = z[:, :-1]
    dual = cho_solve(cho_factor(gram+(4/len(x))*(m@m.T)), response)
    slopes = np.vstack(((4/len(x))*(m.T@dual), np.zeros(8)))
    factors = np.sqrt(1.+np.abs(slopes.T))
    loadings = np.zeros((8+g.n, g.d))
    loadings[:8] = slopes.T/factors
    loadings[8:, -1] = (response-z@slopes).T.ravel()
    return g, Design(center, scale, z, current, slopes, cho_factor(gram)), (factors, loadings)


@dataclass
class Model:
    design: Design
    theta: np.ndarray
    arm: str
    trial: int

    def predict(self, x):
        """Return one row per query and one column per gauge in original units."""
        validate(x)
        return np.vstack([self.design.predict(self.theta, self.design.query(x[i:i+256]))[1]
                          for i in range(0, len(x), 256)])


def choose(rows):
    """Validation RMSE only. The first minimum favors fewer updates."""
    def best(entries):
        return min(entries, key=lambda key: float(rows[key]['validation']))
    return {'warm': GRID[0], **{a: best(k for k in GRID if k[0] == a) for a in POWERS},
            'selected': best(GRID)}


def train(x, y, val, truth, *, controls=False):
    """Fit both powers from one common start, selecting among five checkpoints."""
    validate(val, truth)
    g, design, pair = initialize(x, y)
    query = design.query(val)
    energy, d = g.y@g.y, g.dist(pair[1])
    check(0 < energy < np.inf, 'Degenerate response energy')
    rows, models = {}, {}
    for arm, j in GRID:
        if arm == 'warm':
            theta, norm, fusion, losses = parameters(g, *pair), 0., 0., []
        else:
            graph = g.with_power(POWERS[arm])
            norm = graph.fusion_norm(d)
            check(0 < norm < np.inf, 'Degenerate graph norm')
            fusion = STRENGTHS[j]*energy/norm
            cfg = replace(BASE, fusion=fusion, outer=3)
            theta, losses = fit(graph, cfg, rate=1/16, initial_pair=pair)
        pred = design.predict(theta, query)[1]
        score = np.sqrt(np.mean((truth-pred)**2, axis=0)).mean()
        check(np.isfinite(score), 'Nonfinite validation error')
        rows[arm, j] = dict(arm=arm, trial=j, energy=energy, norm=norm, fusion=fusion,
                            history=sequence(losses), validation=score)
        models[arm, j] = theta
    chosen = choose(rows)
    if controls:
        return g, design, list(rows.values()), {a: (k, models[k]) for a, k in chosen.items()}
    winner = chosen['selected']
    return Model(design, models[winner], *winner)


def experiment(x, y, n, seed):
    tr, va, te = indices(len(x), str(n), seed)
    g, design, trials, models = train(x[tr], y[tr], x[va], y[va], controls=True)
    query = design.query(x[te])
    scores = []

    def record(arm, key, pred):
        result = metrics(list(y[te].T), pred.T.ravel())
        check(result.pop('undefined') == 0, 'Undefined random-holdout NMSE')
        scores.append(dict(arm=arm, source=key[0], trial=key[1], **result))

    for arm, (key, theta) in models.items():
        plain, aligned = design.predict(theta, query)
        record(arm, key, aligned)
        if arm == 'selected':
            z, current = query[:2]
            ordinary = native_predict(theta, queries(g, [z]*8)).reshape(8, -1).T
            record('weber', key, current+design.scale*ordinary)
            record('kernel', key, plain)
    return [[dict(dataset='RF1', ntrain=n, seed=seed, **row) for row in rows]
            for rows in (trials, scores)]


def run(x, y, n, seed):
    return [*half18.run(x, y, 'RF1', n, seed), *experiment(x, y, n, seed)]


def files(out, n):
    return [out/f'{n}_{tag}.csv' for tag in TAGS]


def batch(cache, out, n):
    paths = files(out, n)
    check(not any(p.exists() for p in paths), 'Use a new output directory')
    out.mkdir(parents=True, exist_ok=True)
    raw = data('RF1', cache)
    tables = [[] for _ in paths]
    for seed in SEEDS:
        for table, records in zip(tables, run(*raw, n, seed), strict=True):
            table.extend(records)
        print(n, seed, flush=True)
    for path, table in zip(paths, tables, strict=True):
        save(path, table)


def verify(trials, tests):
    check([(r['arm'], int(r['trial'])) for r in trials] == GRID, 'Unexpected RF1 grid')
    grid, norms, initial = {}, {}, {}
    for r in trials:
        a, j = r['arm'], int(r['trial'])
        grid[a, j] = r
        energy, norm, fusion = map(float, (r['energy'], r['norm'], r['fusion']))
        check(0 < energy < np.inf and energy == float(trials[0]['energy'])
              and 0 <= float(r['validation']) < np.inf, 'Invalid energy or validation score')
        if a == 'warm':
            check(norm == fusion == 0 and not r['history'], 'Unexpected warm optimization')
        else:
            check(0 < norm < np.inf and norm == norms.setdefault(a, norm)
                  and fusion == STRENGTHS[j]*energy/norm, 'Invalid fusion calibration')
            h = history(r['history'], 4)
            check(np.isclose(h[0], initial.setdefault(j, h[0]), atol=1e-11, rtol=1e-12),
                  'Mismatched initial costs')
    winners = choose(grid)
    winners.update(weber=winners['selected'], kernel=winners['selected'])
    check([r['arm'] for r in tests] == list(winners), 'Incorrect test coverage')
    for row in tests:
        check((row['source'], int(row['trial'])) == winners[row['arm']]
              and all(0 <= float(row[k]) < np.inf for k in KEYS)
              and float(row['mae']) <= float(row['rmse'])+1e-12, 'Invalid selection or score')
    chosen = next(r for r in tests if r['arm'] == 'selected')
    forced = next(r for r in tests if r['arm'] == chosen['source'])
    check(all(chosen[k] == forced[k] for k in KEYS), 'Selected predictions changed')


def summary(n, runs):
    for metric in KEYS:
        values = {}
        for previous, tests in runs:
            for row in previous:
                key = row['arm']
                name = key if key in half18.OLD else 'v18_'+key
                values.setdefault(name, []).append(float(row[metric]))
            for row in tests:
                values.setdefault(row['arm'], []).append(float(row[metric]))
        for arm, numbers in values.items():
            delta = np.subtract(values['selected'], numbers)
            yield dict(ntrain=n, metric=metric, arm=arm, count=len(numbers),
                       mean=np.mean(numbers), sd=np.std(numbers, ddof=1),
                       selected_minus_arm=delta.mean(), paired_sd=delta.std(ddof=1),
                       wins=np.sum(delta < 0), ties=np.sum(delta == 0))


def window(x, y, n, ids):
    meta, tr, va, te = ids
    tr = tr[:n]
    model = train(x[tr], y[tr], x[va], y[va])
    delta = damping16.calibrate(x[tr], y[tr], x[va], y[va])
    predictions = damping16.predict(delta, x[te])
    q = model.design.query(x[te])
    predictions['kernel'], predictions['selected'] = model.design.predict(model.theta, q)
    for arm, pred in predictions.items():
        for row in damping16.by_gauge(arm, pred, y[te]):
            yield dict(ntrain=n, **meta, **row)


def window_batch(out, cache):
    out.mkdir(parents=True, exist_ok=True)
    path = out/'gauges.csv'
    check(not path.exists(), 'Use a fresh output directory for windows')
    raw = data('RF1', cache)
    rows = []
    for n in SIZES:
        for ids in windows():
            rows.extend(window(*raw, n, ids))
            print(n, ids[0], flush=True)
    save(path, rows)


def window_summary(out, raw):
    arms = (*damping16.ARMS, 'kernel', 'selected')
    rows = read(out/'gauges.csv')
    size = 8*len(arms)
    check(len(rows) == len(SIZES)*24*size, 'Missing RF1 gap controls')
    pos = 0
    for n in SIZES:
        scores = {a: [] for a in arms}
        for ids in windows():
            meta, tr, va, te = ids
            block = rows[pos:pos+size]
            pos += size
            if raw is not None and meta['window'] == 0:
                check(block == strings(window(*raw, n, ids)), 'Gap replay mismatch')
            check(len(np.unique(tr[:n])) == n and tr[:n].max()+120 < va.min()
                  and va.max()+120 < te.min(), 'Insufficient gap')
            for j, arm in enumerate(arms):
                part = block[8*j:8*j+8]
                for gauge, r in enumerate(part):
                    keys = dict(**meta, ntrain=n, arm=arm, gauge=gauge)
                    check(all(r[k] == str(v) for k, v in keys.items())
                          and r['variance'] == block[gauge]['variance'], 'Invalid window record')
                scores[arm].append(damping16.aggregate(part))
        for metric in KEYS:
            values = {a: np.array([r[metric] for r in s]) for a, s in scores.items()}
            for arm, vector in values.items():
                yield dict(ntrain=n, metric=metric, arm=arm, windows=len(vector),
                           mean=vector.mean(), sd=vector.std(ddof=1),
                           wins=int((values['selected'] < vector).sum()),
                           ties=int((values['selected'] == vector).sum()),
                           undefined=sum(r['undefined'] for r in scores[arm]))


def audit(out, cache=None, create=False):
    raw = data('RF1', cache) if cache is not None else None
    rows = []
    for n in SIZES:
        tables = [read(path) for path in files(out, n)]
        for t, count in zip(tables, (8, 6, 6, len(GRID), 6), strict=True):
            check([(r['dataset'], int(r['ntrain']), int(r['seed'])) for r in t]
                  == [('RF1', n, s) for s in SEEDS for _ in range(count)], 'Missing RF1 splits')
        runs = []
        for seed in SEEDS:
            blocks = [[r for r in t if int(r['seed']) == seed] for t in tables]
            half18.verify(*blocks[:3], tasks=8)
            verify(*blocks[3:])
            if raw is not None and seed == SEEDS[0]:
                check(blocks == [strings(t) for t in run(*raw, n, seed)], 'RF1 replay mismatch')
            runs.append((blocks[2], blocks[4]))
        rows.extend(summary(n, runs))
    summaries = [(out/'summary.csv', rows), (out/'windows.csv', list(window_summary(out, raw)))]
    if create:
        check(not any(p.exists() for p, _ in summaries), 'Summary already exists')
        for path, rows in summaries:
            save(path, rows)
    for path, rows in summaries:
        check(read(path) == strings(rows), 'Summary mismatch')
    print('Checked RF1 controls, histories, choices and scores.' +
          (' Replayed both first seeds.' if raw is not None else ''))


def small():
    rng = np.random.default_rng(19)
    x, y = rng.normal(size=(420, 64)), rng.normal(size=(420, 8))
    n, s = 20, SEEDS[0]
    tr, va, te = indices(len(x), str(n), s)
    x[tr[1]] = x[tr[0]]
    g, design, pair = initialize(x[tr], y[tr])
    warm = parameters(g, *pair).reshape(8, n, 65)
    fitted = design.current+np.einsum('nd,tnd->nt', design.train, warm)*design.scale
    np.testing.assert_allclose(fitted, y[tr], atol=1e-12)
    w, alpha = alignment(design.train[:1], design.train)
    check(w[0, 0] == w[0, 1] and np.isclose(w.sum(), 1) and alpha[0, 0] == 1,
          'Tied registration failed')
    model = train(x[tr], y[tr], x[va], y[va])
    forecast = model.predict(x[te])
    np.testing.assert_allclose(model.predict(x[te[:3]]), forecast[:3], atol=1e-11)
    trials, tests = experiment(x, y, n, s)
    verify(trials, tests)
    scores = metrics(list(y[te].T), forecast.T.ravel())
    check(all(scores[k] == tests[3][k] for k in KEYS), 'Direct mode disagreement')
    y[te] += 100
    after, changed = experiment(x, y, n, s)
    check(after == trials and all(r['rmse'] > 90 for r in changed), 'Test labels leaked')
    for edit in (dict(history='1 2'), dict(validation=np.nan), dict(norm=0)):
        with np.testing.assert_raises(ValueError):
            verify(trials[:-1]+[dict(trials[-1], **edit)], tests)
    with np.testing.assert_raises(ValueError):
        verify(trials, tests[:-1]+[dict(tests[-1], source='wrong')])
    with np.testing.assert_raises(ValueError):
        model.predict(x[te, :-1])
    print('RF1 warm reconstruction, ties, batch invariance, holdout isolation and audit passed.')


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=Path('results/river19'))
    parser.add_argument('--cache', default='.cache')
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--run', choices=('100', '200', 'windows'))
    for action in ('check', 'summarize', 'audit', 'replay'):
        mode.add_argument('--'+action, action='store_true')
    args = parser.parse_args()
    if args.run == 'windows':
        window_batch(args.out, args.cache)
    elif args.run:
        batch(args.cache, args.out, int(args.run))
    elif args.check:
        small()
    else:
        audit(args.out, args.cache if args.replay else None, args.summarize)
