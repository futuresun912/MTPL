"""MMTPL exponent selection under nested validation budgets. See power13.md."""
from argparse import ArgumentParser
from dataclasses import replace
from itertools import tee
from pathlib import Path

import numpy as np

from fast_models import metrics, native_predict, objective, parameters, queries
from power11 import (KEYS, NAMES, POLICIES, POWERS, RATES, SIZES, STRENGTHS, candidates,
                     data, direction, edge_ratios, evaluate, guarded, profiles, projected,
                     refine, split)
from tune import save

SEEDS = range(1340270, 1340290)
BUDGETS = (50, 100, 200)


def validation(theta, query, means, truth):
    """Predict the full validation fold once. Each score uses its own prefix only."""
    pred = native_predict(theta, query).reshape(len(means), -1) + means[:, None]
    if pred.shape[1] != max(BUDGETS):
        raise ValueError('Unexpected validation size')
    out = {}
    for n in BUDGETS:
        rmse = metrics([y[:n] for y in truth], pred[:, :n].ravel())['rmse']
        if not np.isfinite(rmse):
            raise ArithmeticError('Invalid validation score')
        out[n] = rmse
    return out


def train(g, val, truth, means, name):
    """Reuse each v11 start, trajectory and validation prediction for three budgets."""
    q = queries(g, val)
    energy = g.y@g.y
    local = g.i >= g.T
    graphs = (g, g.with_power(.5))
    log, fits, starts = {}, {}, {}
    for index in range(2):
        kind, base, (a, b), _ = next(r for r in profiles(g, name, index) if 'v11' in r[3])
        starts[index] = parameters(g, a, b)
        raw = validation(starts[index], q, means, truth)
        dist = g.dist(b)
        if name == 'RF1':
            delta = guarded(g, direction(g, a, b, name))[0]
            moves = iter(tee(candidates(g, b, delta), len(graphs)*len(STRENGTHS)))
        for graph in graphs:
            norm = graph.fusion_norm(dist)
            if min(energy, norm) <= 0:
                raise ValueError('Nonpositive response or graph energy')
            if name == 'SARCOS':
                delta = projected(graph, a, b, dist, base.smooth)
                moves = iter(tee(candidates(g, b, delta), len(STRENGTHS)))
            for j, strength in enumerate(STRENGTHS):
                cfg = replace(base, fusion=strength*energy/norm, outer=3)
                initial = objective(graph, a, b, cfg, dist=dist)[0]
                theta, history, final, alpha = refine(
                    graph, cfg, (a, b), initial, next(moves), RATES[name])
                scores = validation(theta, q, means, truth)
                trial = 2*index+j
                key = trial, graph.p
                fits[key] = theta
                log[key] = dict(trial=trial, p=graph.p, init=kind, ridge=cfg.ridge,
                                local=cfg.local, energy=energy, norm=norm, fusion=cfg.fusion,
                                strength=strength, step=alpha, history=' '.join(map(str, history.tolist())),
                                **edge_ratios(dist[local], final[local]),
                                **{f'val_{k}': scores[k] for k in BUDGETS},
                                **{f'raw_{k}': raw[k] for k in BUDGETS})
    return log, fits, starts


def decisions(log):
    """Freeze choices using validation columns. Exact exponent ties favor p=1."""
    for budget in BUDGETS:
        start = min(range(2), key=lambda j: log[2*j, 1.][f'raw_{budget}'])
        scores = np.array([[log[i, p][f'val_{budget}'] for p in POWERS] for i in range(4)])
        common = int(scores.mean(axis=1).argmin())
        separate = scores.argmin(axis=0)
        power = POWERS[scores.min(axis=0).argmin()]
        for j, p in enumerate(POWERS):
            for policy in POLICIES:
                idx = int(separate[j]) if policy == 'independent' else common
                yield dict(nval=budget, policy=policy, p=p, trial=idx, best=start,
                           auto=int(policy == 'independent' and p == power))


def run(x, y, name, n, seed):
    g, val, truth, test, targets, means = split(x, y, name, seed, n)
    log, fits, starts = train(g, val, truth, means, name)
    chosen = list(decisions(log))
    q = queries(g, test)
    meta = dict(dataset=name, ntrain=n, seed=seed)
    rows, cache = [], {}

    def score(key, theta):
        if key not in cache:
            cache[key] = evaluate(theta, q, means, targets)
        return cache[key]

    for selection in chosen:
        key = selection['trial'], selection['p']
        k = selection['best']
        raw = score(k, starts[k])
        rows.append(dict(**meta, **selection, **score(key, fits[key]),
                         **{'start_'+metric: raw[metric] for metric in KEYS}))
    return rows, [dict(**meta, **r) for r in log.values()]


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('name', choices=NAMES)
    parser.add_argument('--cache', default='.cache')
    parser.add_argument('--out', type=Path, default=Path('results/power/v13'))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    x, y = data(args.name, args.cache)
    tests = args.out/(args.name+'.csv')
    trials = args.out/(args.name+'_trials.csv')
    if tests.exists() or trials.exists():
        parser.error('Use fresh paths')
    rows, trace = [], []
    for n in SIZES:
        for seed in SEEDS:
            a, b = run(x, y, args.name, n, seed)
            rows.extend(a)
            trace.extend(b)
        save(tests, rows)
        save(trials, trace)
        print(args.name, n, len(rows), len(trace), flush=True)
