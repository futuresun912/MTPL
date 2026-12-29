"""Computer rating calibration for MTPL and MMTPL. See ratings11.md."""
from argparse import ArgumentParser
from dataclasses import asdict, replace
from pathlib import Path
from statistics import mean, stdev

import numpy as np

from audit_tuning import check, read
from computer10 import rating_step
from fast_models import dot, fit, metrics, native_predict, objective, parameters, queries
from controlled import Fold
from mt_ratings import RANK, directions, plans
from repeated import load, partition
from residual_step import accept, designs, grid, intercept, pilot_fit
from tune import save


SEEDS = {'MTPL': (1150270,), 'MMTPL': (1150270, 1160270, 1170270)}
ARMS = ('start', 'calibrated_start', 'v10', 'full')
SIZE = 20
METRICS = ('rmse', 'nmse', 'mae', 'pooled')


def original(f, p):
    """Retain the start, objective and fitted factors of the v10 solver."""
    s, g, cache = f.study, f.g, f.fields
    info = {}
    if g.method == 'MMTPL':
        _, a, b, residual, cfg = pilot_fit(s, p)
        shared, local = rating_step(g, a, residual, cache)
        delta = np.vstack([shared, local])*(1.5*p.plan.residual/.875)
        moved, _, _, _ = accept(g, cfg, a, b, delta)
        start = a, moved
        pred, h = fit(g, cfg, initial_pair=start, rate=.25, local_fraction=p.fraction,
                      diagnostics=info, keep_factors=True)
        u, v = info['pair']
        shift = np.zeros_like(v)
        shift[:g.T, -1] = intercept(g, u, pred)
        v, _, before, last = accept(g, cfg, u, v, shift)
        check(before == h[-1], 'Wrong post-fit loss')
    else:
        key = p.strength, p.noise
        if key not in cache:
            a, b = s.initialize(replace(p, residual=0.))
            w = a*b[:g.T]
            cache[key] = w, *directions(g, w, cache)
        w, slope, local, scores = cache[key]
        a = np.empty((g.T, g.d, RANK))
        a[:, :, 0] = w+p.residual*slope
        a[:, :, 1:] = local
        b = np.zeros((g.T+g.n, RANK))
        b[:g.T, 0] = 1.
        b[g.T:, 1:] = .1*scores
        start = a, b
        cfg = replace(p.params(), rank=RANK, outer=2)
        _, h = fit(g, cfg, initial_pair=start, warm_steps=1, rate=p.rate,
                   diagnostics=info, keep_factors=True)
        u, v = info['pair']
        last = h[-1]
    check(np.isfinite(h).all() and np.all(np.diff(h) <= 0) and 0 <= last <= h[0], 'Bad fit')
    return start, (u, v), cfg, h[0], last


def catalogue(g, cache):
    if 'catalogue' not in cache:
        z, ids, _, _ = designs(g, cache)
        unseen = np.ones((g.T, len(z)), bool)
        unseen[g.task, ids] = False
        rows = [z[mask] for mask in unseen]
        counts = np.array(list(map(len, rows)))
        if min(counts) < 1 or min(counts) != max(counts):
            raise ValueError('Expected distinct ratings and an incomplete catalogue for every task')
        x = np.stack(rows)
        gram = x @ x.transpose(0, 2, 1)
        ridge = .25*np.eye(gram.shape[-1])
        cache['catalogue'] = queries(g, rows), np.linalg.solve(gram+ridge, x)
    return cache['catalogue']


def prepare_step(g, pair, cache, *, theta=None):
    q, ridge = catalogue(g, cache)
    if theta is None:
        theta = parameters(g, *pair)
    pred = native_predict(theta, q).reshape(g.T, -1)
    y = np.stack(g.ys)
    sd = y.std(axis=1)
    contrast = -((pred[:, :, None]-y[:, None, :])**2)/(sd*sd+.2)[:, None, None]
    return ridge, pred, y, sd, contrast


def proposal(g, pair, setup, kappa=.5, scale=.375, power=.25, cap=1.03):
    ridge, pred, y, sd, contrast = setup
    weights = np.exp((contrast-contrast.max(axis=2, keepdims=True))/kappa)
    weights /= weights.sum(axis=2, keepdims=True)
    expected = np.einsum('tnm,tm->tn', weights, y)
    slope = scale*np.einsum('tn,tnd->td', expected-pred, ridge)
    gain = np.minimum((sd/2.25)**power, cap)
    a, b = pair
    change = a*(gain-1.).reshape((-1,)+(1,)*(a.ndim-1))
    delta = np.zeros_like(b)
    if g.method == 'MMTPL':
        z = a+change
        delta[:g.T] = slope*z/(z*z+.001)
    else:
        z = b[:g.T, :1]
        change[:, :, 0] += slope*z/(z*z+.001)
    return change, delta


def update(g, pair, steps, cfg, bound, last):
    a, b = pair
    da, db = steps
    for gamma in (1., .5, .25, .125):
        trial = a+gamma*da, b+gamma*db
        loss = objective(g, *trial, cfg)[0]
        if np.isfinite(loss) and loss < bound:
            return parameters(g, *trial), loss, gamma
    return parameters(g, *pair), last, 0.


def candidates(method):
    if method == 'MTPL':
        return [p for arm, i, p in plans() if arm == 'svd']
    return list(grid('Computer'))


def profile(method, p):
    return asdict(p if method == 'MTPL' else p.plan)


def fit_arms(f, p):
    """Compare v10 and calibrated versions of the raw and fitted models."""
    start, pair, cfg, bound, last = original(f, p)
    g = f.g
    def calibration(ab):
        return proposal(g, ab, prepare_step(g, ab, f.fields))
    def result(theta, loss, step):
        return theta, dict(initial=bound, final=loss, fraction=step)

    raw = tuple(v+d for v, d in zip(start, calibration(start), strict=True))
    full = update(g, pair, calibration(pair), cfg, bound, last)
    return dict(start=result(parameters(g, *start), bound, 0.),
                calibrated_start=result(parameters(g, *raw), objective(g, *raw, cfg)[0], 1.),
                v10=result(parameters(g, *pair), last, 0.), full=result(*full))


def prepare(method, x, y, query):
    f = Fold(method, 'Computer', x, y, query)
    f.fields = {}
    return f


def select(f, val, seed):
    method = f.g.method
    trace, best = [], {}
    for i, p in enumerate(candidates(method)):
        for arm, (theta, info) in fit_arms(f, p).items():
            err = f.study.score(theta, f.q, val)
            score = err['rmse']
            check(np.isfinite(score), 'Nonfinite validation score')
            row = dict(method=method, seed=seed, arm=arm, trial=i, n_train=f.g.n,
                       validation=score, **profile(method, p), **info)
            trace.append(row)
            if arm not in best or score < best[arm][0]['validation']:
                best[arm] = row, theta, p
    return best, trace


def evaluate(study, theta, q, truth, *, return_prediction=False):
    """Retain primary metrics and separately pool all task-level MSEs and variances."""
    target = np.stack(truth)
    pred = native_predict(theta, q).reshape(target.shape)+study.mu[:, None]
    primary = metrics(truth, pred.ravel())
    mse = ((target-pred)**2).mean(axis=1)
    var = target.var(axis=1, ddof=1)
    valid = var > 1e-15
    check(valid.any() and (var[~valid] == 0).all(), 'Unexpected test variance')
    np.testing.assert_allclose(primary['nmse'], (mse[valid]/var[valid]).mean(), rtol=1e-12)
    scores = dict(**primary, mse_all=mse.sum(), mse_omitted=mse[~valid].sum(),
                  variance=var.sum(), pooled=mse.sum()/var.sum())
    return (scores, pred) if return_prediction else scores


def run(raw, method, seed, *, predictions=None):
    x, y = partition(*raw, 'Computer', method, seed)
    f = prepare(method, x[0], y[0], x[1])
    best, trace = select(f, y[1], seed)
    # Preserve the v10 split and refit policy of each paper.
    refit = method == 'MTPL'
    if refit:
        train = [np.vstack(pair) for pair in zip(*x[:2], strict=True)]
        labels = [np.concatenate(pair) for pair in zip(*y[:2], strict=True)]
        f = prepare(method, train, labels, x[2])
    q = queries(f.g, x[2])
    tests, states = [], {}
    for arm, (row, theta, p) in best.items():
        if refit and row['trial'] not in states:
            states[row['trial']] = fit_arms(f, p)
        if refit:
            theta, log = states[row['trial']][arm]
        else:
            log = row
        if predictions is not None:
            predictions[arm] = (native_predict(theta, q).reshape(f.g.T, -1)
                                + f.study.mu[:, None])
        fields = {'fit_'+k: log[k] for k in ('initial', 'final', 'fraction')}
        tests.append(dict(**row, **fields, n_fit=f.g.n, n_test=sum(map(len, y[2])),
                          **evaluate(f.study, theta, q, y[2])))
    return tests, trace


def benchmark(method, bases, folder, cache):
    folder.mkdir(parents=True, exist_ok=True)
    raw = load('Computer', cache)
    for base in bases:
        check(base in SEEDS[method], 'Unknown batch')
        path = folder/f'{method}_{base}.csv'
        trials = folder/f'{method}_{base}_trials.csv'
        check(not path.exists() and not trials.exists(), 'Choose fresh output paths')
        tests, trace = [], []
        for seed in range(base, base+SIZE):
            rows, history = run(raw, method, seed)
            tests.extend(rows)
            trace.extend(history)
            print(method, seed, flush=True)
        save(path, tests)
        save(trials, trace)


def verify_loss(row, prefix=''):
    first, last, step = (float(row[prefix+k]) for k in ('initial', 'final', 'fraction'))
    check(np.isfinite([first, last, step]).all() and min(first, last) >= 0, 'Invalid objective')
    if row['arm'] == 'calibrated_start':
        check(step == 1., 'The raw correction is an unrestricted control')
    elif row['arm'] == 'full':
        check(step in (0., .125, .25, .5, 1.) and last <= first
              and (step == 0. or last < first), 'Invalid joint move')
    else:
        check(step == 0 and last <= first and (row['arm'] != 'start' or first == last),
              'Invalid control loss')


def verify(method, base, tests, trace, size=SIZE):
    options = candidates(method)
    train, fit_n, test_n = (2280, 3040, 760) if method == 'MTPL' else (2660, 2660, 380)
    check(len(options) == 14 and len(tests) == size*len(ARMS) and len(trace) == 14*len(tests),
          'Incomplete batch')
    expected = ((s, i, arm) for s in range(base, base+size) for i in range(14) for arm in ARMS)
    best, starts, old = {}, {}, {}
    for row, (seed, i, arm) in zip(trace, expected, strict=True):
        check(row['method'] == method and int(row['n_train']) == train and
              (int(row['seed']), int(row['trial']), row['arm']) == (seed, i, arm), 'Wrong trial')
        settings = profile(method, options[i])
        check(set(row) == {'method', 'seed', 'arm', 'trial', 'n_train', 'validation',
                           'initial', 'final', 'fraction', *settings}, 'Unexpected trial columns')
        check(all(float(row[k]) == v for k, v in settings.items()), 'Invalid grid')
        check(starts.setdefault((seed, i), row['initial']) == row['initial'], 'Start mismatch')
        verify_loss(row)
        if arm == 'v10':
            old[seed, i] = row['final']
        if arm == 'full' and float(row['fraction']) == 0:
            check(old[seed, i] == row['final'], 'Invalid fallback')
        value = float(row['validation'])
        check(0 <= value < np.inf, 'Invalid validation RMSE')
        key = seed, arm
        if key not in best or value < float(best[key]['validation']):
            best[key] = row

    chosen, coverage = {}, {}
    for row in tests:
        key = seed, arm = int(row['seed']), row['arm']
        check(key in best and key not in chosen, 'Duplicate or unknown test row')
        check(all(row[k] == v for k, v in best[key].items()), 'Incorrect validation choice')
        check((int(row['n_fit']), int(row['n_test'])) == (fit_n, test_n), 'Wrong test split')
        verify_loss(row, 'fit_')
        if method == 'MMTPL':
            check(all(row['fit_'+k] == row[k] for k in ('initial', 'final', 'fraction')),
                  'Unexpected post-selection refit')
        check(all(0 <= float(row[k]) < np.inf for k in METRICS), 'Invalid test result')
        counts = int(row['undefined']), float(row['variance'])
        check(coverage.setdefault(seed, counts) == counts and 0 <= counts[0] < 190 and
              0 < counts[1] < np.inf, 'Inconsistent NMSE coverage')
        omitted, total = float(row['mse_omitted']), float(row['mse_all'])
        check(0 <= omitted <= total and (counts[0] or omitted == 0.) and
              float(row['pooled']) == total/counts[1], 'Incorrect pooled error')
        chosen[key] = row
    return chosen


def summaries(method, found):
    seeds = sorted({s for s, _ in found})
    for arm in ARMS:
        chosen = [found[s, arm] for s in seeds]
        for metric in METRICS:
            values = [float(row[metric]) for row in chosen]
            contrasts = {}
            for control in ('start', 'calibrated_start', 'v10'):
                diff = [v-float(found[s, control][metric]) for s, v in zip(seeds, values)]
                contrasts['delta_'+control] = mean(diff)
                contrasts['wins_'+control] = sum(d < 0 for d in diff)
            yield dict(method=method, arm=arm, metric=metric, n=len(values), mean=mean(values),
                       sd=stdev(values), tasks=190*len(values),
                       undefined=sum(int(r['undefined']) for r in chosen) if metric == 'nmse' else 0,
                       **contrasts)


def audit(folder):
    out = []
    for method, bases in SEEDS.items():
        found = {}
        for base in bases:
            stem = f'{method}_{base}'
            tests, trace = (read(folder/(stem+k)) for k in ('.csv', '_trials.csv'))
            found.update(verify(method, base, tests, trace))
        out.extend(summaries(method, found))
    path = folder/'summary.csv'
    if path.exists():
        check(read(path) == [{k: str(v) for k, v in r.items()} for r in out], 'Summary mismatch')
    else:
        save(path, out)
    for r in out:
        if r['arm'] == 'full':
            print(r['method'], r['metric'], round(r['mean'], 7), 'wins vs v10',
                  r['wins_v10'], 'of', r['n'])


def isolation(cache):
    """Compare the v10 controls and change held-out labels only."""
    from mt_ratings import Ratings
    from transfer_step import fit_full
    raw = load('Computer', cache)
    for method, bases in SEEDS.items():
        seed = bases[0]
        x, y = partition(*raw, 'Computer', method, seed)
        f = prepare(method, x[0], y[0], x[1])
        p = candidates(method)[0]
        if method == 'MTPL':
            old = Ratings(x[0], y[0], x[1]).model(p, 'svd')[0]
        else:
            old = fit_full(f.study, p, {})[0]
        np.testing.assert_array_equal(old, fit_arms(f, p)['v10'][0])
        ids = [np.arange(len(v)) for v in raw[1]]
        _, folds = partition(raw[0], ids, 'Computer', method, seed)
        shifted = [np.array(v, dtype=float, copy=True) for v in raw[1]]
        for v, idx in zip(shifted, folds[2], strict=True):
            v[idx] += 100.
        rows, trace = run(raw, method, seed)
        other, changed = run((raw[0], shifted), method, seed)
        check(trace == changed, 'Test labels changed validation')
        for a, b in zip(rows, other, strict=True):
            check(all(a[k] == b[k] for k in (*trace[0], 'fit_fraction', 'fit_initial', 'fit_final')),
                  'Test labels changed final fit')
            check(b['rmse'] > a['rmse']+80, 'Test response shift undetected')
        print(method, 'v10 parity and test-label isolation passed.')


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=(*SEEDS, 'audit', 'isolation'))
    parser.add_argument('--cache', default='.cache')
    parser.add_argument('--out', type=Path, default=Path('results/ratings11'))
    parser.add_argument('--base', type=int)
    args = parser.parse_args()
    if args.action == 'audit':
        audit(args.out)
    elif args.action == 'isolation':
        isolation(args.cache)
    else:
        batches = [args.base] if args.base is not None else SEEDS[args.action]
        benchmark(args.action, batches, args.out, args.cache)
