"""RF1 initialization, interpolation and ordered holdouts. See river15.md."""
from argparse import ArgumentParser
from dataclasses import replace
from itertools import product
from pathlib import Path
from time import process_time_ns

import numpy as np
from scipy.sparse import csr_matrix

from fast_models import fit, metrics, native_predict, parameters, start
from half_pair import prepare, score as validation_rmse
from power8 import first_edges
from power11 import RATES, STRENGTHS, settings
from power14 import (KEYS, POWERS, check, choose_start, data, evaluate, history, queries, read,
                     save, sequence, train as reference)

# The first two random sizes revisit v14. The rest extend it to PR Table 4.
BATCHES = {'300': 20, '500': 20, '800': 10, '1200': 10, '1800': 10, 'ordered': 8}
FOLLOWUP = {'300': 10, '500': 10}
FIRST = 1550270
GAP = 120


def initialize(g):
    """One local ridge per training center, sharing each solve across gauges."""
    x = g.xs[0]
    if g.method != 'MMTPL' or g.T != 8 or g.d != 65 or not np.all(x[:, -1] == 1.):
        raise ValueError('Expected an RF1 training graph with an intercept')
    i, j, weights = first_edges(g)
    adjacency = csr_matrix((weights, (i, j)), shape=(len(x), len(x)))
    adjacency = adjacency + adjacency.T
    degree = np.diff(adjacency.indptr)
    _, cfg, _, _ = next(settings('RF1', len(x)))
    y = np.column_stack(g.ys)
    penalty = cfg.ridge*np.eye(g.d)
    penalty[-1, -1] *= .01
    base = np.linalg.solve(x.T@x + penalty, x.T@y)
    residual = y - x@base
    a, b = start(g, cfg, initial_slopes=base.T)
    rows = b[g.T:].reshape(g.T, len(x), g.d)
    z = x[:, :-1]
    for k in np.unique(degree[degree > 0]):
        ids = np.flatnonzero(degree == k)
        nb = adjacency.indices[adjacency.indptr[ids, None] + np.arange(k)]
        dx = z[nb] - z[ids, None]
        dy = residual[nb] - residual[ids, None]
        # Normalize each secant separately. A floor bounds short-edge leverage.
        scale = np.sqrt(np.einsum('nkd,nkd->nk', dx, dx) + 2e-5)
        dx /= scale[:, :, None]
        dy /= scale[:, :, None]
        xt = dx.transpose(0, 2, 1)
        if k < z.shape[1]:
            gradient = xt @ np.linalg.solve(dx@xt + .05*np.eye(k), dy)
        else:
            gradient = np.linalg.solve(xt@dx + .05*np.eye(z.shape[1]), xt@dy)
        bias = np.einsum('nd,ndt->nt', z[ids], gradient)
        rows[:, ids, :-1] = gradient.transpose(2, 0, 1)/a[:, None, :-1]
        rows[:, ids, -1] = (residual[ids]-bias).T/a[:, -1, None]
    return cfg, (a, b)


def indices(length, batch, seed):
    """Random nested training sets or forward splits separated by unused rows."""
    rng = np.random.default_rng(seed)
    if batch != 'ordered':
        order = rng.permutation(length)
        train, val, test = order[400:400+int(batch)], order[200:400], order[:200]
        if len(train) != int(batch):
            raise ValueError('Insufficient RF1 samples')
        return train, val, test
    # Non-overlapping test blocks at eight equally spaced cutoffs.
    if not FIRST <= seed < FIRST+BATCHES['ordered'] or length < 3200:
        raise ValueError('Invalid ordered holdout index or source length')
    ends = np.linspace(length//2, length, BATCHES['ordered'], dtype=int)
    end = ends[seed-FIRST]
    test = np.arange(end-200, end)
    val = test-(200+GAP)
    train = rng.choice(val[0]-GAP, 500, replace=False)
    check(train.max()+GAP < val.min() and val.max()+GAP < test.min(), 'Window overlap')
    return train, val, test


def baseline(g, val, truth, means):
    trace, winners = reference(g, val, truth, means, 'RF1')
    logs, models = [], {}
    for p in POWERS:
        stage, trial, score, theta = winners[p, 'selected']
        rows = [r for r in trace if r['p'] == p]
        scores = [rows[0]['start'], *(r['short'] for r in rows),
                  next(r['extended'] for r in rows if r['extended'] != '')]
        logs.append(dict(p=p, stage=stage, trial=trial, validation=score,
                         scores=sequence(scores)))
        models[p, 'v14'] = theta
    return logs, models


def run(x, y, batch, seed, mode):
    if mode not in ('v14', 'v15', 'anchored', 'guarded'):
        raise ValueError('Unknown RF1 experiment')
    ids = indices(len(x), batch, seed)
    g, val, truth, test, targets, means = prepare(x, y, 'RF1', *ids)
    tick = process_time_ns()
    if mode == 'v14':
        log, models = baseline(g, val, truth, means)
    else:
        log, models = train(g, val, truth, means, anchored=mode != 'v15', guard=mode == 'guarded')
    elapsed = process_time_ns()-tick
    meta = dict(batch=batch, seed=seed)
    query = queries(g, test)
    results = []
    for (p, arm), theta in models.items():
        if batch == 'ordered':
            # A gauge can be constant in a contiguous test window. Keep its
            # errors for RMSE and MAE and count it as undefined only for NMSE.
            pred = native_predict(theta, query).reshape(g.T, -1)+means[:, None]
            scores = metrics(targets, pred.ravel())
        else:
            scores = evaluate(theta, query, means, targets)
        results.append(dict(**meta, p=p, arm=arm, **scores))
    return [dict(**meta, **r) for r in log], results, dict(**meta, cpu_ns=elapsed)


def experiment(folder, cache, batch, mode, followup=False):
    if followup:
        folder = folder/'followup'
    folder.mkdir(parents=True, exist_ok=True)
    files = [folder/f'{batch}_{mode}_{tag}.csv' for tag in ('trials', 'tests', 'timing')]
    if any(f.exists() for f in files):
        raise FileExistsError('Use a new output directory')
    x, y = data('RF1', cache)
    run(x, y, '100', 1500000, mode)
    tables = [[], [], []]
    first = FIRST+10000 if followup else FIRST
    for seed in range(first, first+(FOLLOWUP if followup else BATCHES)[batch]):
        for table, block in zip(tables, run(x, y, batch, seed, mode)):
            table.extend(block if isinstance(block, list) else [block])
        print(mode, batch, seed, flush=True)
    for file, table in zip(files, tables):
        save(file, table)


def midpoint(g, pair, anchor):
    """Average task and local slopes in predictor space, then factor once."""
    a, b = pair
    c, d = anchor
    nodes = np.r_[np.arange(g.T), g.task]
    value = .5*(b*a[nodes] + d*c[nodes])
    if np.any(a == 0):
        raise ValueError('Missing starting factor')
    return a, value/a[nodes]


def protect(g, pair, anchor):
    """Use the v10 training-only reliability rule before joint optimization."""
    y = np.stack(g.ys)
    sd = y.std(axis=1)
    skip = (sd < np.median(sd)/8) | (np.abs(y).max(axis=1) > 8*sd)
    nodes = np.r_[skip, skip[g.task]]
    a, b = pair
    c, d = anchor
    return (np.where(skip[:, None], c, a), np.where(nodes[:, None], d, b)), skip


def train(g, val, truth, means, *, anchored=False, guard=False):
    """Keep both powers separate. The initial predictor is a diagnostic only."""
    base, pair = initialize(g)
    query = queries(g, val)
    meta = {}
    if anchored or guard:
        _, anchor, assignment, errors = choose_start(g, 'RF1', query, means, truth)
        pair = midpoint(g, pair, anchor)
        meta = dict(assignment=sequence(assignment), prior_scores=sequence(errors.flat))
        if guard:
            pair, skip = protect(g, pair, anchor)
            meta.update(protected=sequence(skip))
    energy = g.y@g.y
    distance = g.dist(pair[1])
    models = {(1., 'warm'): parameters(g, *pair)}
    log = []
    for graph in (g, g.with_power(.5)):
        norm = graph.fusion_norm(distance)
        check(0 < norm < np.inf and 0 < energy < np.inf, 'Invalid RF1 scale')
        candidates, scores, histories = [], [], []
        for strength in STRENGTHS:
            cfg = replace(base, fusion=strength*energy/norm, outer=3)
            theta, loss = fit(graph, cfg, initial_pair=pair, rate=RATES['RF1'])
            candidates.append(theta)
            scores.append(validation_rmse(theta, query, means, truth))
            histories.append(sequence(loss))
        best = int(np.argmin(scores))
        models[graph.p, 'joint'] = candidates[best]
        log.append(dict(**meta, p=graph.p, energy=energy, norm=norm, trial=best,
                        scores=sequence(scores), validation=scores[best],
                        weak=histories[0], strong=histories[1]))
    return log, models


def validate(log, results, mode):
    check([float(r['p']) for r in log] == list(POWERS), 'Power coverage')
    if mode == 'v14':
        expected = [(p, 'v14') for p in POWERS]
    else:
        expected = [(1., 'warm'), *((p, 'joint') for p in POWERS)]
    check([(float(r['p']), r['arm']) for r in results] == expected, 'Missing model')
    check(all(0 <= float(r[k]) < np.inf for r in results for k in KEYS), 'Invalid error')
    first = {}
    for r in log:
        scores = np.array(r['scores'].split(), float)
        check(len(scores) == (4 if mode == 'v14' else 2) and
              np.all(np.isfinite(scores)) and scores.min() >= 0 and
              float(r['validation']) == scores.min(), 'Invalid validation minimum')
        best = int(scores.argmin())
        if mode == 'v14':
            stage = ('start', 'short', 'short', 'extended')[best]
            trial = -1 if best == 0 else int(scores[1:3].argmin())
            check(r['stage'] == stage and int(r['trial']) == trial, 'v14 stage')
        else:
            if mode in ('anchored', 'guarded'):
                errors = np.array(r['prior_scores'].split(), float).reshape(3, 8)
                check(np.isfinite(errors).all() and errors.min() >= 0 and
                      r['prior_scores'] == log[0]['prior_scores'] and
                      r['assignment'] == sequence(errors.argmin(axis=0)), 'Invalid anchor')
                if mode == 'guarded':
                    mask = np.array(r['protected'].split(), float)
                    check(mask.shape == (8,) and np.isin(mask, [0., 1.]).all() and
                          r['protected'] == log[0]['protected'], 'Protection mismatch')
            e, norm = float(r['energy']), float(r['norm'])
            check(0 < e < np.inf and 0 < norm < np.inf and e == float(log[0]['energy'])
                  and int(r['trial']) == best, 'v15 choice')
            for k, frac in zip(('weak', 'strong'), STRENGTHS):
                loss = history(r[k], 4)
                # Both strengths and powers share exactly one starting pair.
                reduced = loss[0]-frac*e
                check(np.isclose(first.setdefault('cost', reduced), reduced,
                                 rtol=1e-10, atol=1e-9), 'Different starting costs')


def strings(rows):
    return [{k: str(v) for k, v in row.items()} for row in rows]


def records(folder, batch, mode, followup=False):
    count = (FOLLOWUP if followup else BATCHES)[batch]
    first = FIRST+10000 if followup else FIRST
    width = 2 if mode == 'v14' else 3
    tables = []
    for tag, size in [('trials', 2), ('tests', width), ('timing', 1)]:
        rows = read(folder/f'{batch}_{mode}_{tag}.csv')
        check(len(rows) == count*size and all(
            row['batch'] == batch and int(row['seed']) == first+i//size
            for i, row in enumerate(rows)), 'Wrong split coverage')
        tables.append([rows[i:i+size] for i in range(0, len(rows), size)])
    for log, test, timing in zip(*tables):
        validate(log, test, mode)
        check(int(timing[0]['cpu_ns']) > 0, 'Invalid time')
    return tables


def audit(folder, cache, replay=False, followup=False):
    if followup:
        folder = folder/'followup'
    summaries, durations = [], []
    if replay:
        x, y = data('RF1', cache)
    for batch, n in (FOLLOWUP if followup else BATCHES).items():
        tables, times = [], []
        for mode in (('v14', 'v15', 'anchored') if followup else ('v14', 'v15')):
            logs, results, timing = records(folder, batch, mode, followup)
            tables.append(results)
            times.append(np.median([int(row[0]['cpu_ns']) for row in timing])/1e9)
            if replay:
                a, b, _ = run(x, y, batch, FIRST+10000 if followup else FIRST, mode)
                check(strings(a) == logs[0] and strings(b) == results[0], 'Replay mismatch')
        durations.append(dict(batch=batch, n=n, v14_s=times[0], v15_s=times[1],
                              ratio=times[0]/times[1]))
        if followup:
            durations[-1].update(anchored_s=times[2])
        if batch == 'ordered':
            for group in zip(*tables):
                missing = {int(row['undefined']) for block in group for row in block}
                check(len(missing) == 1 and 0 <= missing.pop() < 8, 'NMSE coverage')
        for j, k in product(range(2), KEYS):
            def values(index, slot):
                return np.array([float(row[slot][k]) for row in tables[index]])

            old, warm, new = values(0, j), values(1, 0), values(1, j+1)
            diff = new-old
            summaries.append(dict(batch=batch, p=POWERS[j], metric=k, n=n, v14=old.mean(),
                                  warm=warm.mean(), joint=new.mean(), delta=diff.mean(),
                                  paired_sd=diff.std(ddof=1), wins=int((diff < 0).sum()),
                                  vs_warm=int((new < warm).sum())))
            if followup:
                anchored = values(2, j+1)
                summaries[-1].update(anchored=anchored.mean(), anchor_warm=values(2, 0).mean(),
                                     vs_joint=int((anchored < new).sum()),
                                     vs_v14=int((anchored < old).sum()))
    for tag, rows in [('summary', summaries), ('time', durations)]:
        path = folder/(tag+'.csv')
        if path.exists():
            check(strings(rows) == read(path), 'Summary mismatch')
        else:
            save(path, rows)
    print('Verified RF1 validation choices, objective traces and summaries.')


def check_small():
    rng = np.random.default_rng(150)
    x, y = rng.normal(size=(440, 64)), rng.normal(size=(440, 8))
    x[1:5] = x[0]   # coincident designs must have finite derivatives
    seed = FIRST
    ids = indices(len(x), '40', seed)
    x[ids[0][1:5]] = x[ids[0][0]]
    g, val, truth, test, targets, means = prepare(x, y, 'RF1', *ids)
    _, pair = initialize(g)
    theta = parameters(g, *pair)
    np.testing.assert_allclose(np.einsum('nd,nd->n', theta, g.x), g.y, atol=1e-10)
    _, anchor, _, _ = choose_start(g, 'RF1', queries(g, val), means, truth)
    np.testing.assert_allclose(parameters(g, *midpoint(g, pair, anchor)),
                               .5*(theta+parameters(g, *anchor)), atol=1e-10)
    altered = y.copy()
    altered[ids[2]] += 100
    with np.testing.assert_raises(ValueError):
        prepare(x, y, 'RF1', ids[0], ids[1], ids[1])
    for mode in ('v14', 'v15', 'anchored', 'guarded'):
        logs, scores, _ = run(x, y, '40', seed, mode)
        validate(strings(logs), strings(scores), mode)
        new, result, _ = run(x, altered, '40', seed, mode)
        check(logs == new and all(b['rmse'] > a['rmse']+90
              for a, b in zip(scores, result, strict=True)), 'Test label isolation')
        for change in (dict(validation=-1), dict(trial=5), dict(scores='nan 1')):
            with np.testing.assert_raises(ValueError):
                validate(strings([dict(logs[0], **change), logs[1]]), strings(scores), mode)
    for seed in range(FIRST, FIRST+BATCHES['ordered']):
        i, j, k = indices(9125, 'ordered', seed)
        check(len(set(i)) == 500 and len(j) == len(k) == 200
              and i.max()+120 < j.min() and j.max()+120 < k.min(), 'Time gap')
    print('RF1 center predictions, split separation, label isolation and log checks passed.')


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    task = parser.add_mutually_exclusive_group(required=True)
    task.add_argument('--check', action='store_true')
    task.add_argument('--run', choices=['v14', 'v15', 'anchored'])
    task.add_argument('--audit', action='store_true')
    task.add_argument('--replay', action='store_true')
    parser.add_argument('--batch', choices=list(BATCHES))
    parser.add_argument('--followup', action='store_true')
    parser.add_argument('--cache', default='.cache')
    parser.add_argument('--out', type=Path, default=Path('results/river15'))
    args = parser.parse_args()
    if args.batch and not args.run:
        parser.error('--batch applies to --run only')
    if args.run == 'anchored' and not args.followup:
        parser.error('Use --followup for anchored starts')
    if args.followup and args.batch and args.batch not in FOLLOWUP:
        parser.error('Follow-up only covers training sizes 300 and 500')
    if args.run:
        batches = FOLLOWUP if args.followup else BATCHES
        for batch in [args.batch] if args.batch else batches:
            experiment(args.out, args.cache, batch, args.run, args.followup)
    elif args.check:
        check_small()
    else:
        audit(args.out, args.cache, args.replay, args.followup)
