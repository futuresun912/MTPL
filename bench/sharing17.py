"""Computer ratings with cross-fitted task sharing. See sharing17.md."""
from argparse import ArgumentParser
from copy import copy
from dataclasses import replace
from pathlib import Path

import numpy as np

from audit_tuning import check, read
from factor_scale import restrict
from fast_models import fit, native_predict, parameters, queries
from ratings11 import candidates, evaluate, update
from ratings11_oof import blocks
from power14 import sequence, history
from ratings12 import calibrate, direction, learn, models, prepare
from repeated import load, partition
from tune import save


def peer_terms(ids, y, hidden, count):
    """Student-to-student transfer based solely on co-rated designs."""
    tasks, n = y.shape
    seen = np.zeros((tasks, count))
    values = np.zeros_like(seen)
    rows = np.arange(tasks)[:, None]
    seen[rows, ids] = 1.
    check(np.all(seen.sum(axis=1) == n) and not seen[rows, hidden].any()
          and np.all(seen.sum(axis=0) > 0), 'Incomplete or overlapping catalogue')
    sd = np.sqrt(y.var(1, keepdims=True)+.5)
    values[rows, ids] = (y-y.mean(1, keepdims=True))/sd
    energy = (values**2)@seen.T
    sim = (values@values.T)/np.sqrt((energy+2.)*(energy.T+2.))
    np.fill_diagonal(sim, 0.)
    result = []
    for temp in (0., 4., 12.):
        weights = np.exp(temp*sim)
        level = ((weights@values)/(weights@seen))[rows, hidden]
        result.extend([level, level*(sd-2.)])
    return np.stack(result, axis=-1)


def learn_sharing(f, probe=None):
    """Reuse the original four masked fits for both calibration designs."""
    beta, terms, residual = learn(f, return_rows=True, probe=probe)
    y = f.study.y
    z, ids, _, _ = f.fields['designs']
    ids = ids.reshape(y.shape)
    covariates = []
    for held in np.array_split(np.arange(y.shape[1]), 4):
        keep = np.ones(y.shape[1], bool)
        keep[held] = False
        covariates.append(peer_terms(ids[:, keep], y[:, keep], ids[:, held], len(z)))
    extra = np.concatenate(covariates, axis=1)
    coef = calibrate(np.concatenate([extra, terms], axis=2), residual)
    # The inference list is in the same per-task design order as ratings11.catalogue.
    unseen = np.ones((len(y), len(z)), bool)
    unseen[np.arange(len(y))[:, None], ids] = False
    pending = np.nonzero(unseen)[1].reshape(len(y), -1)
    pooled = peer_terms(ids, y, pending, len(z))
    k = extra.shape[-1]
    return beta, coef[k:]-beta, pooled@coef[:k], coef[:k]


def revised(g, state, sharing, weight):
    _, delta, pooled, _ = sharing
    shift = state['terms']@delta+pooled
    extra = direction(g, state['pair'], state['setup'][0], shift)
    changes = tuple(old+weight*d for old, d in zip(state['correction'], extra, strict=True))
    args = state['pair'], changes, state['cfg'], state['bound'], state['last']
    theta, loss, step = update(g, *args)
    pair = tuple(x+step*z for x, z in zip(state['pair'], changes, strict=True))
    return theta, pair, loss, step


RATES = {'MTPL': 1/16, 'MMTPL': 1/4}
MULTIPLIERS = (0., 1., 16., 256.)
SEEDS = range(1710270, 1710290)
FOLLOWUP = range(1750270, 1750290)
ROTATIONS = (1711270, 1712270)
ARMS = ('v16', 'refined', 'shared', 'local', 'joint')


def refine(g, pair, cfg, *, multiplier=1., part='full'):
    """Only the task-task penalty changes. All local edges keep their weights."""
    if multiplier != 1.:
        check(g.method == 'MMTPL' and g.p == 1 and multiplier in MULTIPLIERS,
              'Invalid task graph')
        g = copy(g)
        g.w = g.w.copy()
        g.w[g.i < g.T] *= multiplier
    return fit(g, replace(cfg, outer=2), part, initial_pair=pair, rate=RATES[g.method])


def crossfit(f):
    """Score task coupling on four masked subsets using the fixed inner profile."""
    if f.g.method == 'MTPL':
        return learn_sharing(f), 1., []
    x = f.g.x.reshape(f.g.T, -1, f.g.d)
    scores = []

    def probe(inner, pair, cfg, held):
        q = queries(inner.g, list(x[:, held]))
        truth = f.study.y[:, held]
        row = []
        for weight in MULTIPLIERS:
            theta, _ = refine(inner.g, pair, cfg, multiplier=weight)
            pred = native_predict(theta, q).reshape(truth.shape)+inner.study.mu[:, None]
            row.append(np.mean(np.sqrt(np.mean((truth-pred)**2, axis=1))))
        scores.append(row)

    sharing = learn_sharing(f, probe)
    check(np.isfinite(scores).all(), 'Invalid inner errors')
    return sharing, MULTIPLIERS[np.argmin(np.mean(scores, axis=0))], np.ravel(scores)


def select(f, yval, beta):
    """Use the same fourteen v16 candidates and freeze one winner for all arms."""
    target = np.stack(yval)
    scores, best = [], np.inf
    for p in candidates(f.g.method):
        state = {}
        theta, info = models(f, p, beta, full_only=True, state=state)['full']
        pred = native_predict(theta, f.q).reshape(target.shape)+f.study.mu[:, None]
        val = np.sqrt(np.mean((pred-target)**2, axis=1)).mean()
        check(np.isfinite(val), 'Invalid selection score')
        if val < best:
            best, chosen = val, (theta, info, state)
        scores.append(val)
    return scores, chosen


def warm(method, x, y, val, truth, *, adaptive):
    """Retain the v16 selection and MTPL refit, optionally learning peer effects."""
    f = prepare(method, x, y, val)
    if method == 'MTPL':
        scores, _ = select(f, truth, learn(f))
        xx = [np.vstack(t) for t in zip(x, val, strict=True)]
        yy = [np.concatenate(t) for t in zip(y, truth, strict=True)]
        f = prepare(method, xx, yy, None)
    if adaptive:
        sharing, mult, inner = crossfit(f)
        beta = sharing[0]
    else:
        beta = learn(f)
        sharing, mult, inner = None, 1., []
    if method == 'MTPL':
        state = {}
        p = candidates(method)[np.argmin(scores)]
        theta, info = models(f, p, beta, full_only=True, state=state)['full']
    else:
        scores, (theta, info, state) = select(f, truth, beta)
    return f, scores, theta, info, state, sharing, mult, inner


def train(method, x, y, val, truth, *, controls=True, adaptive=True):
    """Return the fitted graph, coefficients and trace without any test access."""
    f, scores, theta, info, state, sharing, mult, inner = warm(
        method, x, y, val, truth, adaptive=adaptive)
    g = f.g
    baseline = tuple(u+info['fraction']*z for u, z in
                     zip(state['pair'], state['correction'], strict=True))
    if adaptive:
        start, pair, loss, step = revised(g, state, sharing, .5)
    else:
        start, pair, loss, step = theta, baseline, info['final'], info['fraction']
    cfg = state['cfg']
    trace = dict(trial=np.argmin(scores), validation=sequence(scores), inner=sequence(inner),
                 multiplier=mult, weights=sequence(sharing[-1]) if adaptive else '', initial=state['bound'],
                 base=info['final'], proposal=loss, fraction=step)
    models_out = {}
    if controls:
        models_out['v16'] = theta
        if adaptive:
            models_out['shared'] = start
        np.testing.assert_array_equal(theta, parameters(g, *baseline))
        folded = restrict(g, pair, 'local')
        np.testing.assert_array_equal(start, parameters(g, *folded))
        for arm, initial, part in [('refined', baseline, 'full'), ('local', pair, 'local')]:
            if not adaptive and arm == 'refined':
                continue
            models_out[arm], h = refine(g, initial, cfg, part=part, multiplier=mult)
            trace[arm] = sequence(h)
    models_out['joint'], h = refine(g, pair, cfg, multiplier=mult)
    trace['joint'] = sequence(h)
    if controls and method == 'MMTPL':
        for arm, strength in [('no_edges', 0.), ('unit', 1.)]:
            if not adaptive and arm == 'unit':
                continue
            if mult == strength:
                models_out[arm], trace[arm] = models_out['joint'], trace['joint']
            else:
                models_out[arm], h = refine(g, pair, cfg, multiplier=strength)
                trace[arm] = sequence(h)
    return f, models_out, trace


def run(raw, method, seed, rotation=0, *, adaptive=True):
    x, y = partition(*raw, 'Computer', method, seed)
    f, preds, trace = train(method, x[0], y[0], x[1], y[1], adaptive=adaptive)
    q = queries(f.g, x[2])
    meta = dict(method=method, rotation=rotation, seed=seed)
    rows, forecast = [], {}
    for arm, theta in preds.items():
        scores, forecast[arm] = evaluate(f.study, theta, q, y[2], return_prediction=True)
        rows.append(dict(**meta, arm=arm, **scores))
    return dict(**meta, **trace), rows, forecast


def batches(raw, method, rotation, fixed=False):
    if rotation:
        yield from blocks(raw, method, rotation)
    else:
        for seed in (FOLLOWUP if fixed else SEEDS):
            yield seed, raw, None


def experiment(folder, cache, method, rotate, fixed=False):
    folder.mkdir(parents=True, exist_ok=True)
    stem = method+('_rotate' if rotate else '')
    paths = [folder/f'{stem}_{s}.csv' for s in ('trials', 'tests', 'tasks')][:3 if rotate else 2]
    check(not any(p.exists() for p in paths), 'Choose a new output directory')
    raw = load('Computer', cache)
    target = np.stack(raw[1])
    logs, tests, tasks = [], [], []
    for base in ROTATIONS if rotate else (0,):
        errors = {}
        for seed, data, ids in batches(raw, method, base, fixed):
            log, results, forecasts = run(data, method, seed, base, adaptive=not fixed)
            logs.append(log)
            tests.extend(results)
            if rotate:
                for arm, pred in forecasts.items():
                    if arm not in errors:
                        errors[arm] = np.full(target.shape, np.nan)
                    idx = np.arange(len(target))[:, None], ids
                    errors[arm][idx] = target[idx]-pred
            print(method, seed, flush=True)
        for arm, e in errors.items():
            check(np.isfinite(e).all(), 'Catalogue gap')
            for k, row in enumerate(e):
                tasks.append(dict(method=method, rotation=base, arm=arm, task=k,
                                  mse=np.mean(row**2), mae=np.abs(row).mean(),
                                  variance=target[k].var(ddof=1)))
    for path, table in zip(paths, (logs, tests, tasks)):
        save(path, table)


METRICS = ('rmse', 'mae', 'nmse', 'pooled')


def arms(method, fixed=False):
    if fixed:
        common = ('v16', 'local', 'joint')
        return (*common, 'no_edges') if method == 'MMTPL' else common
    return (*ARMS, 'no_edges', 'unit') if method == 'MMTPL' else ARMS


def validate(log, tests, method, seed, base, fixed=False):
    check(all(r['method'] == method and int(r['seed']) == seed and int(r['rotation']) == base
              for r in [log, *tests]), 'Split mismatch')
    check(len(tests) == len(arms(method, fixed)) and {r['arm'] for r in tests} == set(arms(method, fixed)),
          'Incomplete paired test results')
    def vector(key, size):
        v = np.asarray(log[key].split(), float)
        check(len(v) == size and np.isfinite(v).all(), 'Invalid '+key)
        return v
    vector('weights', 0 if fixed else 6)
    validation = vector('validation', 14)
    check(min(validation) >= 0 and validation.argmin() == int(log['trial']), 'Profile selection')
    mult = float(log['multiplier'])
    if fixed:
        check(not log['inner'] and mult == 1. and log['proposal'] == log['base'],
              'Expected unmodified v16 start')
    elif method == 'MMTPL':
        cv = vector('inner', 16).reshape(4, 4)
        check(cv.min() >= 0 and mult == MULTIPLIERS[cv.mean(axis=0).argmin()],
              'Task penalty selection')
    else:
        check(mult == 1. and not log['inner'], 'Unexpected MTPL task graph')
    bound = float(log['initial'])
    check(float(log['fraction']) in (0., .125, .25, .5, 1.) and bound < np.inf and
          all(0 <= float(log[k]) <= bound for k in ('proposal', 'base')), 'Bad correction')
    scores = {r['arm']: r for r in tests}
    for a in set(arms(method, fixed))-{'v16', 'shared'}:
        h = history(log[a], 3)
        if a == 'unit' or (a == 'joint' and mult == 1.):
            check(h[0] == float(log['proposal']), 'Joint start mismatch')
        if a == 'refined' and mult == 1.:
            check(h[0] == float(log['base']), 'Control start mismatch')
    for r in tests:
        check(all(0 <= float(r[k]) < np.inf for k in (*METRICS, 'mse_all', 'mse_omitted'))
              and 0 <= int(r['undefined']) < 190 and 0 < float(r['variance']) < np.inf
              and float(r['mae']) <= float(r['rmse'])+1e-10
              and float(r['mse_omitted']) <= float(r['mse_all'])
              and float(r['pooled']) == float(r['mse_all'])/float(r['variance'])
              and all(str(r[k]) == str(tests[0][k]) for k in ('variance', 'undefined')),
              'Inconsistent metrics')
    if not fixed and method == 'MMTPL' and mult in (0., 1.):
        a = 'unit' if mult else 'no_edges'
        check(log[a] == log['joint'] and
              all(scores['joint'][k] == scores[a][k] for k in METRICS), 'Control mismatch')
    return scores


def rotated(rows, method, base, folds):
    """Aggregate the 20 predictions per task before computing any ratios."""
    check(len(rows) == 190*len(arms(method)), 'Missing students')
    result = {}
    ref = None
    for arm in arms(method):
        chunk = [r for r in rows if r['arm'] == arm]
        check([int(r['task']) for r in chunk] == list(range(190)) and
              all(int(r['rotation']) == base and r['method'] == method for r in chunk),
              'Student coverage')
        mse, mae, var = [np.array([float(r[k]) for r in chunk]) for k in ('mse','mae','variance')]
        check(np.isfinite([mse, mae, var]).all() and min(var) >= 0 and min(mae) >= 0
              and np.all(mse+1e-12 >= mae**2) and (ref is None or np.array_equal(var, ref)),
              'Invalid rotated errors')
        ref = var
        check(np.isclose(mse.sum(), np.mean([float(s[arm]['mse_all']) for s in folds]),
                         rtol=1e-12) and np.isclose(mae.mean(), np.mean(
                             [float(s[arm]['mae']) for s in folds]), rtol=1e-12),
              'Rotated errors disagree with fold scores')
        ok = var > 1e-15
        result[arm] = dict(rmse=np.sqrt(mse).mean(), mae=mae.mean(), nmse=(mse[ok]/var[ok]).mean(),
                           pooled=mse.sum()/var.sum(), undefined=int((~ok).sum()))
    return result


def strings(rows):
    return [{k: str(v) for k, v in r.items()} for r in rows]


def audit(folder, create=False, cache=None, fixed=False):
    raw = load('Computer', cache) if cache is not None else None
    summary = []
    for method in RATES:
        for rotate in ([False] if fixed else [False, True]):
            stem = method+('_rotate' if rotate else '')
            trials, tests = [read(folder/(stem+'_'+tag+'.csv')) for tag in ('trials', 'tests')]
            size = len(arms(method, fixed))
            n = 5 if method == 'MTPL' else 10
            tasks = read(folder/(stem+'_tasks.csv')) if rotate else []
            total = len(ROTATIONS)*n if rotate else len(SEEDS)
            check(len(trials) == total and len(tests) == total*size and
                  len(tasks) == (190*size*len(ROTATIONS) if rotate else 0), 'Study size')
            runs = []
            for j, base in enumerate(ROTATIONS if rotate else (0,)):
                folds = []
                for i, seed in enumerate(range(base, base+n) if rotate else (FOLLOWUP if fixed else SEEDS)):
                    k = j*n+i
                    log, rows = trials[k], tests[k*size:(k+1)*size]
                    folds.append(validate(log, rows, method, seed, base, fixed))
                    if raw is not None and i == 0:
                        _, data, _ = next(batches(raw, method, base, fixed))
                        actual, values, _ = run(data, method, seed, base, adaptive=not fixed)
                        check(strings([actual, *values]) == [log, *rows], 'Replay mismatch')
                if rotate:
                    width = 190*size
                    runs.append(rotated(tasks[j*width:(j+1)*width], method, base, folds))
                else:
                    runs = folds
            for metric in METRICS:
                v = {a: np.array([float(r[a][metric]) for r in runs]) for a in arms(method, fixed)}
                for a, values in v.items():
                    delta = v['joint']-values
                    summary.append(dict(method=method, suite='rotate' if rotate else 'random',
                                        metric=metric, arm=a, count=len(values), mean=values.mean(),
                                        sd=values.std(ddof=1), joint_minus_arm=delta.mean(),
                                        median_delta=np.median(delta), paired_sd=delta.std(ddof=1),
                                        joint_wins=sum(delta < 0), ties=sum(delta == 0),
                                        undefined=sum(int(r[a]['undefined']) for r in runs)))
    path = folder/'summary.csv'
    if create:
        check(not path.exists(), 'Summary exists')
        save(path, summary)
    check(read(path) == strings(summary), 'Summary mismatch')
    print('Checked fixed continuation' if fixed else 'Checked calibration, choices and rotations')


def small():
    from ratings12 import run as reference
    rng = np.random.default_rng(171)
    raw = [rng.normal(size=(20, 13))]*36, list(rng.normal(size=(36, 20)))
    for method in RATES:
        seed = SEEDS[0]
        log, tests, forecasts = run(raw, method, seed)
        validate(log, tests, method, seed, 0)
        predictions = {}
        base, _ = reference(raw, method, seed, full_only=True, predictions=predictions)
        check(log['trial'] == base[0]['trial'], 'Changed baseline trial')
        np.testing.assert_array_equal(predictions['full'], forecasts['v16'])
        x, y = partition(*raw, 'Computer', method, seed)
        f, coefs, _ = train(method, x[0], y[0], x[1], y[1], controls=False)
        check(list(coefs) == ['joint'], 'Unnecessary controls')
        direct = evaluate(f.study, coefs['joint'], queries(f.g, x[2]), y[2], return_prediction=True)
        np.testing.assert_array_equal(forecasts['joint'], direct[1])
        _, idx = partition(raw[0], [np.arange(20)]*36, 'Computer', method, seed)
        new = np.array(raw[1])
        new[np.arange(len(new))[:, None], np.stack(idx[2])] += 100.
        other, rows, out = run((raw[0], list(new)), method, seed)
        check(log == other and all(np.array_equal(out[a], forecasts[a]) for a in out)
              and all(r['rmse'] > 90 for r in rows), 'Test response leakage')
        for edits in (dict(trial=-1), dict(multiplier=-1), dict(joint='1 2'),
                      dict(weights='nan'), dict(proposal=-1)):
            with np.testing.assert_raises(ValueError):
                validate(dict(log, **edits), tests, method, seed, 0)
        with np.testing.assert_raises(ValueError):
            validate(log, tests[:-1], method, seed, 0)
    # The nearest-peer estimates cannot use the held rows of any student.
    ids = np.stack([rng.permutation(20) for _ in range(36)])
    y = np.asarray(raw[1])
    def peer(v):
        return peer_terms(ids[:, 4:], v[:, 4:], ids[:, :4], 20)
    changed = y.copy()
    changed[:, :4] += 100.
    np.testing.assert_array_equal(peer(y), peer(changed))
    with np.testing.assert_raises(ValueError):
        peer_terms(ids, y, ids[:, :4], 20)
    print('Checked v16 parity, direct path, test isolation and corrupted logs')


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--cache', default='.cache')
    parser.add_argument('--out', type=Path, default=Path('results/sharing17'))
    parser.add_argument('--fixed', action='store_true', help='Separate fixed-penalty follow-up')
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--run', choices=RATES)
    for option in ('check', 'audit', 'summarize', 'replay'):
        mode.add_argument('--'+option, action='store_true')
    args = parser.parse_args()
    folder = args.out/'fixed' if args.fixed else args.out
    if args.run:
        for rotate in ([False] if args.fixed else [False, True]):
            experiment(folder, args.cache, args.run, rotate, args.fixed)
    elif args.check:
        small()
    else:
        audit(folder, args.summarize, args.cache if args.replay else None, args.fixed)
