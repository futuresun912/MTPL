"""Follow-up RF1 stability check on fresh seeds, p=1. See power10.md."""
from argparse import ArgumentParser
from dataclasses import replace
from pathlib import Path
from statistics import mean

import numpy as np

from audit_tuning import check, read
from datasets import load
from fast_models import fit, metrics, native_predict, objective, parameters, queries
from half_pair import split
from power5_audit import save
from power9 import RATE, STRENGTHS, WARM, river_start, settings
from power10 import RATES, SIZES, candidates, direction, refine

SEEDS = range(1100270, 1100290)
MODES = ('start', 'path', 'anchor', 'guard')
KEYS = ('rmse', 'nmse', 'mae')


def guarded(g, delta):
    """Damp noisy directions and skip low-scale or extreme training tasks."""
    y = np.stack(g.ys)
    sd = y.std(axis=1)
    keep = (sd >= np.median(sd)/8) & (np.abs(y).max(axis=1) <= 8*sd)
    gain = min(1., y.shape[1]/(4*(g.d-1)))
    return delta*(gain*keep[g.task, None]), int((~keep).sum()), gain


def evaluate(theta, query, means, truth):
    pred = native_predict(theta, query).reshape(len(means), -1)+means[:, None]
    z = metrics(truth, pred.ravel())
    check(not z['undefined'] and np.isfinite(list(z.values())).all(), 'Invalid error metrics')
    return {k: z[k] for k in KEYS}


def select(g, val, truth, means):
    q = queries(g, val)
    log, chosen = [], {}

    def add(mode, i, theta, h, step=0., skipped=0, gain=0.):
        cost = evaluate(theta, q, means, truth)
        check(np.isfinite(h).all() and np.all(np.diff(h) <= 0), 'Nonmonotone target loss')
        row = dict(mode=mode, trial=i, skipped=skipped, gain=gain, step=step,
                   loss=' '.join(map(str, h)), **{'val_'+k: v for k, v in cost.items()})
        log.append(row)
        if mode not in chosen or row['val_rmse'] < chosen[mode][0]['val_rmse']:
            chosen[mode] = row, theta

    energy = g.y@g.y
    for i, (kind, base, _, _) in enumerate(settings('RF1', len(g.xs[0]))):
        a, b = river_start(g, base, kind == 'lag')
        add('start', i, parameters(g, a, b), [])
        dist = g.dist(b)
        raw = direction(g, a, b, 'RF1')
        safe, skipped, scale = guarded(g, raw)
        for j, strength in enumerate(STRENGTHS):
            idx = 2*i+j
            p = replace(base, fusion=strength*energy/g.fusion_norm(dist), outer=4-WARM['path'])
            theta, h = fit(g, p, rate=RATE, initial_pair=(a, b), warm_steps=WARM['path'],
                           warm_fraction=.25)
            add('path', idx, theta, h)
            p = replace(p, outer=3)
            initial = objective(g, a, b, p, dist=dist)[0]
            for mode, delta, omit, gain in [('anchor', raw, 0, 1.), ('guard', safe, skipped, scale)]:
                options = candidates(g, b, delta)
                theta, h, _, step = refine(g, p, (a, b), initial, options, RATES['RF1'])
                add(mode, idx, theta, h, step, omit, gain)
    return chosen, log


def run(x, y, seed, n):
    g, val, truth, test, targets, means = split(x, y, 'RF1', seed, n)
    chosen, log = select(g, val, truth, means)
    q = queries(g, test)
    meta = dict(seed=seed, ntrain=n)
    tests = [dict(**meta, **r, **evaluate(theta, q, means, targets)) for r, theta in chosen.values()]
    return tests, [dict(**meta, **r) for r in log]


def audit(folder):
    for n in SIZES:
        scores = read(folder/f'{n}.csv')
        trace = read(folder/f'{n}_trials.csv')
        check(len(scores) == 4*len(SEEDS) and len(trace) == 14*len(SEEDS), 'Wrong trial count')
        for seed in SEEDS:
            for mode in MODES:
                def subset(rows):
                    return [r for r in rows if int(r['seed']) == seed and int(r['ntrain']) == n
                            and r['mode'] == mode]
                rows = subset(trace)
                check([int(r['trial']) for r in rows] == list(range(2 if mode == 'start' else 4)),
                      'Incomplete profiles')
                for r in rows:
                    h = np.array(r['loss'].split(), float)
                    check(not set(KEYS).intersection(r) and all(0 <= float(r['val_'+k]) < np.inf
                          for k in KEYS), 'Invalid validation')
                    check((len(h) == 0) == (mode == 'start') and np.isfinite(h).all()
                          and np.all(np.diff(h) <= 0), 'Invalid trajectory')
                    step = float(r['step'])
                    check(step in (0., .25, .5, 1.) and
                          (not step or (mode in ('guard', 'anchor') and len(h) >= 2 and h[1] < h[0])),
                          'Invalid step')
                    if mode == 'guard':
                        check(0 <= int(r['skipped']) <= 8 and float(r['gain']) == min(1., n/(4*64)),
                              'Invalid guard')
                best = min(rows, key=lambda r: float(r['val_rmse']))
                test = subset(scores)
                check(len(test) == 1 and all(test[0][k] == v for k, v in best.items())
                      and all(0 <= float(test[0][k]) < np.inf for k in KEYS), 'Incorrect winner')
        for mode in MODES:
            rows = [r for r in scores if r['mode'] == mode]
            print('RF1', n, mode, *(round(mean(float(r[k]) for r in rows), 6) for k in KEYS))


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['audit', *map(str, SIZES)])
    parser.add_argument('folder', type=Path)
    parser.add_argument('--cache', default='.cache')
    args = parser.parse_args()
    if args.action == 'audit':
        audit(args.folder)
    else:
        args.folder.mkdir(parents=True, exist_ok=True)
        target = args.folder/(args.action+'.csv')
        trace = args.folder/(args.action+'_trials.csv')
        if target.exists() or trace.exists():
            raise FileExistsError('Choose fresh paths')
        xs, ys = load('RF1', args.cache)
        check(all(np.array_equal(xs[0], x) for x in xs), 'Need shared RF1 designs')
        scores, trials = [], []
        for seed in SEEDS:
            a, b = run(xs[0], np.column_stack(ys), seed, int(args.action))
            scores.extend(a)
            trials.extend(b)
            print(seed, flush=True)
        save(target, scores)
        save(trace, trials)
