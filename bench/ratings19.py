"""Computer ablations from the first fit, including single-student models.

Use train for the calibrated model, independent for strictly isolated fits.
No function selecting a fit takes the test ratings. See ratings19.md.
"""
from argparse import ArgumentParser
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from audit_tuning import check, read
from fast_models import Graph, Params, fit, native_predict, queries
from ratings11 import candidates, evaluate
from ratings12 import learn, models, prepare
from ratings18 import continue_fit
from repeated import load, partition
from sharing17 import METRICS, history, select, sequence, strings
from tune import save

SEEDS = range(1910270, 1910290)
UNIT = 'MMTPL'
GRID = tuple(Params(r, 0., correction, .25, .25, 1/64, outer=3, inner=2)
             for r in (4., 16., 64.) for correction in (0., .5))
ARMS = ('ridge', 'independent', 'local', 'no_edges', 'joint')
MODES = ('train', 'refit')


def finish(f, state, info):
    pair = tuple(a+info['fraction']*v for a, v in
                 zip(state['pair'], state['correction'], strict=True))
    fitted, trace = continue_fit(f.g, pair, state['cfg'])
    return fitted['joint'], trace['joint']


def merged(x, y, val, truth):
    return ([np.vstack(t) for t in zip(x, val, strict=True)],
            [np.concatenate(t) for t in zip(y, truth, strict=True)])


def train(x, y, val, truth, *, task_edges=True, refit=True):
    """Choose a profile, optionally rebuild calibration on training + validation.

    x and val follow repeated.partition with a final intercept column.
    Return (fold, coefficients, trace). Use predict(fold, coefficients, query).
    """
    mode = 'refit' if refit else 'train'
    _, f, theta, idx, scores, losses = next(
        calibrated(x, y, val, truth, task_edges, modes=(mode,)))
    return f, theta, dict(trial=idx, validation=sequence(scores), loss=losses)


def predict(fold, theta, query):
    """Return one vector of uncentered scores per student."""
    n = np.array(list(map(len, query)))
    pred = native_predict(theta, queries(fold.g, query))
    return np.split(pred+np.repeat(fold.study.mu, n), n.cumsum()[:-1])


def _local_fit(x, y, cfg, linear):
    """Return task by row by feature arrays for one profile."""
    if not linear:
        from isolated import batch
        return batch(x, y, cfg).reshape(x.shape)
    xt = x.transpose(0, 2, 1)
    penalty = np.eye(x.shape[2])*cfg.ridge
    penalty[-1, -1] *= .01
    w = np.linalg.solve(xt@x+penalty, xt@y[:, :, None])
    return np.broadcast_to(w.transpose(0, 2, 1), x.shape)


def independent(x, y, val, truth, *, refit=True, linear=False):
    """Fit and select separately for every student. Supply raw designs + bias.

    Use equally sized blocks of up to 30 training rows including any refit.
    The Computer inputs here use the original ±1 coding throughout. The
    only estimated location is each student's own training rating mean.
    """
    mode = 'refit' if refit else 'train'
    _, theta, mu, choices, scores = next(
        _independent(x, y, val, truth, linear, (mode,)))
    return theta, mu, choices, scores


def _independent(x, y, val, truth, linear, modes):
    # Validation neighbors only. MTPL and MMTPL use the same sample
    # geometry. Skip construction of the complete task graph here.
    xx, yy, held = map(np.stack, (x, y, truth))
    mu = yy.mean(axis=1)
    centered = yy-mu[:, None]
    q = queries(Graph(xx, centered, 'MTPL'), val)
    check(held.ndim == 2 and held.shape[0] == len(xx) and np.isfinite(held).all()
          and all(len(v) == held.shape[1] for v in val), 'Unaligned validation ratings')
    grid = GRID[::2] if linear else GRID
    best = np.full(len(xx), np.inf)
    chosen = np.zeros(len(xx), dtype=int)
    errors = []
    winner = np.empty_like(xx, dtype=float)
    for j, cfg in enumerate(grid):
        theta = _local_fit(xx, centered, cfg, linear)
        pred = native_predict(theta.reshape(-1, xx.shape[2]), q).reshape(held.shape)
        scores = np.sqrt(np.mean((pred+mu[:, None]-held)**2, axis=1))
        check(np.isfinite(scores).all(), 'Nonfinite validation score')
        update = scores < best
        best[update], chosen[update] = scores[update], j
        winner[update] = theta[update]
        errors.append(scores)
    errors = np.column_stack(errors).ravel().tolist()
    if 'train' in modes:
        yield 'train', winner.reshape(-1, xx.shape[2]), mu, chosen.tolist(), errors
    if 'refit' in modes:
        wide, labels = map(np.stack, merged(x, y, val, truth))
        location = labels.mean(axis=1)
        out = np.empty_like(wide, dtype=float)
        for j in np.unique(chosen):
            mask = chosen == j
            out[mask] = _local_fit(wide[mask], labels[mask]-location[mask, None], grid[j], linear)
        yield 'refit', out.reshape(-1, xx.shape[2]), location, chosen.tolist(), errors


def plain(x, y, val, truth, *, refit=False):
    """Compare local, unlinked and joint fits with identical unpooled starts."""
    xx, yy = merged(x, y, val, truth) if refit else (x, y)
    mu = np.array(list(map(np.mean, yy)))
    g = Graph(xx, [b-m for b, m in zip(yy, mu, strict=True)], UNIT)
    q = None if refit else queries(g, val)
    return g, mu, q


def fit_plain(g, p, arm):
    if arm == 'no_edges':
        from copy import copy
        g = copy(g)
        g.w = g.w.copy()
        g.w[g.i < g.T] = 0.
    # share=0 in all six profiles, so every warm slope is student-specific.
    return fit(g, p, 'local' if arm == 'local' else 'full', rate=.5)


def study(x, y):
    """Binary features remove any dependence on other students' feature scales."""
    t, v = x
    b, z = y
    base, location, q = plain(t, b, v, z)
    wider, new_location, _ = plain(t, b, v, z, refit=True)
    for name in ARMS[:2]:
        for mode, theta, mu, chosen, errors in _independent(t, b, v, z, name == 'ridge', MODES):
            graph = base if mode == 'train' else wider
            yield mode, name, graph, mu, theta, ' '.join(map(str, chosen)), errors, ''
    for arm in ARMS[2:]:
        fits = [fit_plain(base, p, arm) for p in GRID]
        scores = []
        for theta, _ in fits:
            pred = native_predict(theta, q).reshape(len(b), -1)+location[:, None]
            scores.append(np.sqrt(np.mean((pred-np.stack(z))**2, axis=1)).mean())
        idx = int(np.argmin(scores))
        theta, loss = fits[idx]
        yield 'train', arm, base, location, theta, idx, scores, sequence(loss)
        theta, loss = fit_plain(wider, GRID[idx], arm)
        yield 'refit', arm, wider, new_location, theta, idx, scores, sequence(loss)


def calibrated(x, y, val, truth, edges, *, modes=MODES):
    """Factor the shared selection out of the two training-size comparisons."""
    f = prepare(UNIT, x, y, val, task_edges=edges)
    scores, (_, info, state) = select(f, truth, learn(f))
    idx = int(np.argmin(scores))
    if 'train' in modes:
        theta, loss = finish(f, state, info)
        yield 'train', f, theta, idx, scores, loss
    if 'refit' not in modes:
        return
    f = prepare(UNIT, *merged(x, y, val, truth), None, task_edges=edges)
    state = {}
    _, info = models(f, candidates(UNIT)[idx], learn(f), full_only=True,
                     state=state)['full']
    theta, loss = finish(f, state, info)
    yield 'refit', f, theta, idx, scores, loss


def run(raw, seed, block):
    if block == 'plain':
        # Computer has ±1 inputs. Recover the original coding directly from
        # the random indices, even when a training column happens to be constant.
        rng = np.random.default_rng(seed)
        order = [np.split(rng.permutation(len(a)), (14, 18)) for a in raw[0]]
        x = [[np.column_stack([a[k[i]], np.ones(len(k[i]))])
              for a, k in zip(raw[0], order, strict=True)] for i in range(3)]
        y = [[a[k[i]] for a, k in zip(raw[1], order, strict=True)] for i in range(3)]
        cases = study(x[:2], y[:2])
    else:
        check(block == 'calibrated', 'Unknown experiment')
        x, y = partition(*raw, 'Computer', UNIT, seed)
        cases = ((mode, arm, f.g, f.study.mu, *data) for arm in ('disconnected', 'calibrated')
                 for mode, f, *data in calibrated(x[0], y[0], x[1], y[1], arm == 'calibrated'))
    trials, tests = [], []
    for mode, arm, g, mu, theta, idx, errors, loss in list(cases):
        keys = dict(seed=seed, mode=mode, arm=arm)
        trials.append(dict(**keys, n=g.n//g.T, trial=idx, validation=sequence(errors), loss=loss))
        scores = evaluate(SimpleNamespace(mu=mu), theta, queries(g, x[2]), y[2])
        tests.append(dict(**keys, **scores))
    return trials, tests


BLOCKS = {'plain': ARMS, 'calibrated': ('disconnected', 'calibrated')}


def validate(block, seed, trials, tests):
    expected = [(str(seed), mode, arm) for arm in BLOCKS[block] for mode in MODES]
    for rows in (trials, tests):
        check([(r['seed'], r['mode'], r['arm']) for r in rows] == expected, 'Incomplete pairs')
    for log, row in zip(trials, tests, strict=True):
        arm = row['arm']
        check(int(log['n']) == (14 if log['mode'] == 'train' else 18), 'Wrong fit size')
        count = 190 if arm in ARMS[:2] else 1
        size = 14 if block == 'calibrated' else (3 if arm == 'ridge' else len(GRID))
        scores = np.array(log['validation'].split(), float).reshape(count, size)
        choices = np.array(log['trial'].split(), int)
        check(np.isfinite(scores).all() and scores.min() >= 0 and
              np.array_equal(scores.argmin(axis=1), choices), 'Validation choice')
        if count == 1:
            history(log['loss'], 3 if block == 'calibrated' else 4)
        else:
            check(not log['loss'], 'Unexpected shared loss')
        rmse, mae, nmse, pooled, mse, omitted, variance = [
            float(row[k]) for k in (*METRICS, 'mse_all', 'mse_omitted', 'variance')]
        check(all(0 <= x < np.inf for x in [rmse, mae, nmse, pooled, mse, omitted, variance])
              and mae <= rmse+1e-12 and rmse**2 <= mse/190+1e-12 and omitted <= mse
              and variance > 0 and np.isclose(pooled, mse/variance, rtol=1e-12, atol=0.)
              and 0 <= int(row['undefined']) < 190, 'Invalid held-out scores')
    for a, b in zip(trials[::2], trials[1::2], strict=True):
        check(all(a[k] == b[k] for k in ('trial', 'validation')), 'Re-selected after refit')


def summarize(tests):
    for metric in METRICS:
        def series(mode, arm):
            return np.array([float(r[metric]) for r in tests
                             if r['mode'] == mode and r['arm'] == arm])
        for mode in MODES:
            for arm in (*ARMS, *BLOCKS['calibrated']):
                a = series(mode, arm)
                # Isolate removing task edges within each initialization family.
                ref = 'joint' if arm in ARMS else 'calibrated'
                b = series(mode, ref)
                delta = b-a
                shift = series('refit', arm)-series('train', arm)
                yield dict(mode=mode, arm=arm, metric=metric, count=len(a), mean=a.mean(),
                           sd=a.std(ddof=1), reference=ref, reference_minus_arm=delta.mean(),
                           delta_sd=delta.std(ddof=1), reference_wins=(delta < 0).sum(),
                           ties=(delta == 0).sum(), refit_minus_train=shift.mean(),
                           refit_wins=(shift < 0).sum())


def paths(folder, block):
    return [folder/(block+'_'+kind+'.csv') for kind in ('trials', 'tests')]


def audit(folder, cache=None, create=False):
    raw = load('Computer', cache) if cache else None
    all_tests = []
    for block, arms in BLOCKS.items():
        trials, tests = map(read, paths(folder, block))
        size = 2*len(arms)
        check(len(trials) == len(tests) == size*len(SEEDS), 'Experiment coverage')
        for j, seed in enumerate(SEEDS):
            section = slice(j*size, (j+1)*size)
            validate(block, seed, trials[section], tests[section])
            if j == 0 and raw is not None:
                a, b = run(raw, seed, block)
                check(strings(a) == trials[section] and strings(b) == tests[section],
                      'Refit mismatch')
        all_tests.extend(tests)
    for seed in SEEDS:
        observed = {(r['undefined'], r['variance']) for r in all_tests if int(r['seed']) == seed}
        check(len(observed) == 1, 'Inconsistent test targets')
    dest = folder/'summary.csv'
    summary = list(summarize(all_tests))
    if create:
        check(not dest.exists(), 'Existing summary')
        save(dest, summary)
    check(read(dest) == strings(summary), 'Summary mismatch')
    print('Verified student-specific choices, equal test sets, losses and summaries.')


def small():
    rng = np.random.default_rng(19001)
    x = [np.column_stack([rng.normal(size=(11, 3)), np.ones(11)]) for _ in range(3)]
    y = [rng.normal(size=11) for _ in x]
    xx, yy = [v[:8] for v in x], [v[:8] for v in y]
    val, truth = [v[8:] for v in x], [v[8:] for v in y]
    for linear in [False, True]:
        for refit in [False, True]:
            opts = dict(linear=linear, refit=refit)
            a, mu, idx, scores = independent(xx, yy, val, truth, **opts)
            b, base, choice, errors = independent(xx[:1], yy[:1], val[:1], truth[:1], **opts)
            np.testing.assert_allclose(a[:len(b)], b, rtol=1e-12, atol=1e-12)
            check(mu[0] == base[0] and idx[0] == choice[0] and
                  np.allclose(scores[:len(errors)], errors, rtol=1e-12, atol=1e-12), 'Cross-student influence')
    # Use a common incomplete catalogue so the four inner fits have all designs.
    codes = np.column_stack([rng.normal(size=(12, 4)), np.ones(12)])
    design = [codes[rng.permutation(12)[:8]] for _ in range(30)]
    response = list(rng.normal(size=(30, 8)))
    calls = []

    def observe(f, pair, cfg, held):
        edge = f.g.i < f.g.T
        check(edge.any() and not f.g.w[edge].any() and (f.g.w[~edge] > 0).all(),
              'Task edges leaked into masked fit')
        calls.append(len(held))

    f = prepare(UNIT, design, response, None, task_edges=False)
    learn(f, probe=observe)
    check(calls == [2]*4 and not f.g.w[f.g.i < f.g.T].any(), 'Calibration coverage')
    print('Checked independent fitting, validation, refit and masked task graph isolation.')


def main():
    p = ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument('--run', choices=BLOCKS)
    for action in ('check', 'summarize', 'audit', 'replay'):
        mode.add_argument('--'+action, action='store_true')
    p.add_argument('--out', type=Path, default=Path('results/ratings19'))
    p.add_argument('--cache', default='.cache')
    args = p.parse_args()
    if args.check:
        small()
    elif args.run:
        args.out.mkdir(parents=True, exist_ok=True)
        logs, results = paths(args.out, args.run)
        check(not logs.exists() and not results.exists(), 'Choose a fresh output directory')
        raw = load('Computer', args.cache)
        trials, tests = [], []
        for seed in SEEDS:
            a, b = run(raw, seed, args.run)
            validate(args.run, seed, strings(a), strings(b))
            trials.extend(a)
            tests.extend(b)
            print(args.run, seed, flush=True)
        save(logs, trials)
        save(results, tests)
    else:
        audit(args.out, args.cache if args.replay else None, args.summarize)


if __name__ == '__main__':
    main()
