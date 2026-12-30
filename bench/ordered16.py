"""RF1 file-order stress test for MMTPL with a fixed current-gauge offset."""
from argparse import ArgumentParser
from dataclasses import replace
from pathlib import Path

import numpy as np

from fast_models import Graph, fit, metrics, native_predict, parameters, queries, start
from river15 import (FIRST, GAP, STRENGTHS, baseline, check, data, indices,
                     history, prepare, read, save, sequence, settings, train)


def changes(x):
    """Current minus past readings, leaving the zero-change origin fixed."""
    z = x.reshape(len(x), 8, 8)
    return (z[:, :1] - z[:, 1:]).reshape(len(x), -1)


def design(x, scale):
    z = np.clip(changes(x)/scale, -4., 4.)
    return np.column_stack((z, np.ones(len(x))))


def initialize(x, y):
    """Predict the increment above the current reading in each task."""
    if (x.shape != (len(x), 64) or y.shape != (len(x), 8) or len(x) < 7 or
            not np.isfinite(x).all() or not np.isfinite(y).all()):
        raise ValueError('Expected aligned, finite RF1 training rows')
    scale = np.maximum(changes(x).std(axis=0), 1e-5)
    z = design(x, scale)
    response = y-x[:, :8]
    g = Graph([z]*8, list(response.T), 'MMTPL')
    _, cfg, _, _ = next(settings('RF1', len(x)))
    cfg = replace(cfg, outer=3, local=1/64, ridge=float(len(x)))
    t = z[:, :-1]
    sd = np.maximum(response.std(axis=0), 1e-5)
    weight = np.ones(len(t))
    slopes = np.zeros((g.d, g.T))
    for step in range(4):
        wr = t.T*weight
        slopes[:-1] = np.linalg.solve(wr@t+cfg.ridge*np.eye(t.shape[1]), wr@response)
        if step < 3:
            residual = (response - z@slopes)/sd
            weight = np.minimum(1., .65/(np.sqrt(np.mean(residual**2, axis=1))+1e-6))
    return g, scale, cfg, start(g, cfg, initial_slopes=slopes.T)


SUITES = {'original': FIRST, 'shifted': 1610270}
ARMS = ('persistence', 'v14', 'v15', 'ridge', 'warm', 'local', 'joint')
METRICS = ('rmse', 'nmse', 'mae')


def split(length, suite, window):
    """Use disjoint test intervals within and across the two suites."""
    if not 0 <= window < 8 or length != 9125:
        raise ValueError('Expected an RF1 window index from 0 to 7')
    seed = SUITES[suite]+window
    if suite == 'original':
        return indices(length, 'ordered', seed)
    test = indices(length, 'ordered', FIRST+window)[2]-260
    val = test-(200+GAP)
    train_ids = np.random.default_rng(seed).choice(val[0]-GAP, 500, replace=False)
    return train_ids, val, test


def predict(theta, q, offset):
    return native_predict(theta, q).reshape(8, -1).T+offset


def legacy(x, y, ids):
    g, val, truth, test, _, means = prepare(x, y, 'RF1', *ids)
    old = baseline(g, val, truth, means)[1][1., 'v14']
    previous = train(g, val, truth, means)[1][1., 'joint']
    q = queries(g, test)
    return dict(v14=predict(old, q, means), v15=predict(previous, q, means))


def by_gauge(arm, pred, truth):
    err = pred-truth
    for k, v in enumerate(truth.var(axis=0, ddof=1)):
        yield dict(arm=arm, gauge=k, variance=v, mse=np.mean(err[:, k]**2),
                   mae=np.mean(np.abs(err[:, k])))


def aggregate(rows):
    mse, mae, var = [np.array([float(r[k]) for r in rows]) for k in ('mse', 'mae', 'variance')]
    valid = var > 1e-15
    check(len(mse) == 8 and valid.any() and np.isfinite([mse, mae, var]).all() and
          np.all(np.array([mse, mae, var]) >= 0) and np.all(mae**2 <= mse+1e-10),
          'Invalid per-gauge errors or variance')
    return dict(rmse=np.sqrt(mse).mean(), nmse=(mse[valid]/var[valid]).mean(),
                mae=mae.mean(), undefined=int((~valid).sum()))


def select(x, y, val, truth, *, controls=True):
    """No test data. Use the same two numerical penalties for both fits."""
    check(len(val) and val.shape == (len(val), 64) and truth.shape == (len(val), 8)
          and np.isfinite(val).all() and np.isfinite(truth).all(), 'Invalid RF1 validation rows')
    g, scale, cfg, pair = initialize(x, y)
    q = queries(g, [design(val, scale)]*8)
    energy = g.y@g.y
    norm = g.fusion_norm(g.dist(pair[1]))
    check(0 < energy < np.inf and 0 < norm < np.inf, 'Degenerate training graph')
    models = {'warm': parameters(g, *pair)}
    logs = []
    for arm, part in (('local', 'local'), ('joint', 'full')):
        if arm == 'local' and not controls:
            continue
        candidates, scores, losses = [], [], []
        for strength in STRENGTHS:
            p = replace(cfg, fusion=strength*energy/norm)
            theta, h = fit(g, p, part=part, initial_pair=pair, rate=1/32)
            err = predict(theta, q, val[:, :8])-truth
            scores.append(np.sqrt(np.mean(err**2, axis=0)).mean())
            losses.append(sequence(h))
            candidates.append(theta)
        trial = int(np.argmin(scores))
        models[arm] = candidates[trial]
        logs.append(dict(arm=arm, selected=trial, scores=sequence(scores),
                         energy=energy, norm=norm, weak=losses[0], strong=losses[1],
                         movement=np.linalg.norm(models[arm]-models['warm'])))
    if not controls:
        del models['warm']
    return g, scale, pair[0]*pair[1][:g.T], models, logs


def forecast(selected, test):
    g, scale, slopes, models, _ = selected
    check(len(test) and test.shape == (len(test), 64) and np.isfinite(test).all(),
          'Invalid RF1 queries')
    z = design(test, scale)
    q = queries(g, [z]*8)
    now = test[:, :8]
    preds = {arm: predict(theta, q, now) for arm, theta in models.items()}
    if 'warm' in models:
        preds['ridge'] = now+z@slopes.T
    return preds


def run(x, y, suite, window):
    ids = split(len(x), suite, window)
    tr, va, te = ids
    meta = dict(suite=suite, window=window, seed=SUITES[suite]+window, end=te[-1]+1)
    selected = select(x[tr], y[tr], x[va], y[va])
    preds = dict(persistence=x[te, :8], **legacy(x, y, ids), **forecast(selected, x[te]))
    rows = []
    for name in ARMS:
        gauges = list(by_gauge(name, preds[name], y[te]))
        summary = aggregate(gauges)
        ref = metrics(list(y[te].T), preds[name].T.ravel())
        check(all(np.isclose(summary[k], ref[k], rtol=1e-11, atol=1e-12) for k in ref),
              'Metric disagreement')
        rows.extend(dict(**meta, **r) for r in gauges)
    return [dict(**meta, **r) for r in selected[-1]], rows


def experiment(folder, cache, suite):
    folder.mkdir(parents=True, exist_ok=True)
    files = [folder/f'{suite}_{tag}.csv' for tag in ('trials', 'gauges')]
    if any(f.exists() for f in files):
        raise FileExistsError('Choose a fresh output folder')
    x, y = data('RF1', cache)
    tables = ([], [])
    for i in range(8):
        for table, block in zip(tables, run(x, y, suite, i)):
            table.extend(block)
        print(suite, i, flush=True)
    for file, rows in zip(files, tables):
        save(file, rows)


def validate(log, rows, suite, window):
    """Rebuild each score and verify coverage, choices and objective traces."""
    tr, va, te = split(9125, suite, window)
    check(len(np.unique(tr)) == 500 and tr.min() >= 0 and tr.max()+GAP < va[0] and
          len(va) == len(te) == 200 and va[-1]+GAP < te[0], 'Invalid chronology')
    check(all(r['suite'] == suite and int(r['window']) == window and
              int(r['seed']) == SUITES[suite]+window and int(r['end']) == te[-1]+1
              for r in log+rows), 'Wrong RF1 split')
    check([r['arm'] for r in log] == ['local', 'joint'], 'Missing fit')
    for r in log:
        scores = np.array(r['scores'].split(), float)
        check(len(scores) == 2 and np.all((0 <= scores) & (scores < np.inf)) and
              int(r['selected']) == scores.argmin(), 'Wrong validation choice')
        check(all(0 < float(r[k]) < np.inf for k in ('movement', 'energy', 'norm'))
              and all(r[k] == log[0][k] for k in ('energy', 'norm')), 'Invalid fit scale')
        for key in ('weak', 'strong'):
            history(r[key], 4)
    check([(r['arm'], int(r['gauge'])) for r in rows] ==
          [(a, i) for a in ARMS for i in range(8)], 'Missing or repeated gauge')
    check(all(r['variance'] == rows[j % 8]['variance'] for j, r in enumerate(rows)),
          'Inconsistent test target variance')
    return {a: aggregate([r for r in rows if r['arm'] == a]) for a in ARMS}


def strings(table):
    return [{k: str(v) for k, v in row.items()} for row in table]


def audit(folder, create=False, cache=None):
    summary, scores, blocks = [], [], []
    if cache is not None:
        x, y = data('RF1', cache)
    for suite in SUITES:
        traces, values = [read(folder/f'{suite}_{key}.csv') for key in ('trials', 'gauges')]
        width = 8*len(ARMS)
        check(len(traces) == 16 and len(values) == 8*width, 'Wrong study size')
        stats = []
        for i in range(8):
            blocks.extend(split(9125, suite, i)[2])
            log, rows = traces[i*2:i*2+2], values[i*width:(i+1)*width]
            stats.append(validate(log, rows, suite, i))
            scores.extend(dict(suite=suite, window=i, arm=a, **s) for a, s in stats[-1].items())
            if cache is not None and i == 0:
                expected = run(x, y, suite, i)
                check([strings(t) for t in expected] == [log, rows], 'First-window replay failed')
        for key in METRICS:
            joint = np.array([s['joint'][key] for s in stats])
            for a in ARMS:
                v = np.array([s[a][key] for s in stats])
                delta = joint-v
                summary.append(dict(suite=suite, metric=key, arm=a, mean=v.mean(),
                                    sd=v.std(ddof=1), median=np.median(v),
                                    joint_minus_arm=delta.mean(), median_delta=np.median(delta),
                                    joint_wins=(delta < 0).sum(), ties=(delta == 0).sum(),
                                    undefined_nmse=sum(s[a]['undefined'] for s in stats)))
    check(len(np.unique(blocks)) == 3200, 'Test intervals overlap')
    for name, table in [('windows', scores), ('summary', summary)]:
        file = folder/f'{name}.csv'
        if create:
            check(not file.exists(), 'Output exists')
            save(file, table)
        check(read(file) == strings(table), 'Inconsistent '+name)
    print('Verified paired RF1 windows, decisions and scores')


def test():
    """Tiny deterministic checks that require no data cache."""
    rng = np.random.default_rng(101)
    x = rng.normal(size=(64, 64))
    y = x[:, :8]+rng.normal(size=(64, 8))
    y[32:48, 2] = 0.
    def build():
        return select(x[:32], y[:32], x[32:48], y[32:48])
    a = build()
    pred = forecast(a, x[48:])
    y[48:] += 500.
    b = build()
    check(a[-1] == b[-1] and all(np.array_equal(pred[k], v)
          for k, v in forecast(b, x[48:]).items()), 'Test responses affected fit')
    shift = rng.normal(size=(16, 8))
    moved = forecast(b, x[48:]+np.tile(shift, (1, 8)))
    check(all(np.allclose(pred[k]+shift, v, atol=1e-10, rtol=1e-10) for k, v in moved.items()),
          'Current-level shift changed increments')
    example = list(by_gauge('constant', x[32:48, :8], y[32:48]))
    check(aggregate(example)['undefined'] == 1, 'Constant gauge handling')
    print('Ordered RF1 checks passed')


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=[*SUITES, 'summarize', 'audit', 'replay', 'test'])
    parser.add_argument('--out', type=Path, default=Path('results/ordered16'))
    parser.add_argument('--cache', type=Path, default=Path('.cache'))
    args = parser.parse_args()
    if args.action == 'test':
        test()
    elif args.action in SUITES:
        experiment(args.out, args.cache, args.action)
    else:
        audit(args.out, args.action == 'summarize', args.cache if args.action == 'replay' else None)
