"""MMTPL with a training-center-preserving local step. See power10.md."""
import argparse
from dataclasses import replace
from itertools import tee
from pathlib import Path

import numpy as np

import power9
from audit_half import POWERS
from datasets import load
from fast_models import dot, fit, objective, parameters, queries
from half_pair import edge_ratios, score, split
from initializers import tangent_start
from power5 import SIZES, STRENGTHS
from power5_audit import save
from power8 import NAMES, correct
from power9 import river_start, settings

SEEDS = range(1030270, 1030290)
RATES = {'RF1': 1/16, 'SARCOS': 1/8}
MODES = ('short', 'anchor')
STEPS = (1., .5, .25)


def direction(g, a, b, name):
    """Move only local coefficients, leaving every center's prediction fixed."""
    if g.method != 'MMTPL' or not g.equal or np.any(a == 0):
        raise ValueError('Expected equally sized MMTPL tasks and nonzero factors')
    x = g.x[:, :-1]
    scale = a[g.task]
    slopes = b[g.T:, :-1]*scale[:, :-1]
    if name == 'RF1':
        # Keep 1/4 of the radial change. This limits the compensating
        # intercept needed when a secant correction follows a large input.
        _, proposed = correct(g, (a, b))
        move = (proposed[g.T:, :-1]-b[g.T:, :-1])*scale[:, :-1]
        radial = dot(x, move)/np.maximum(dot(x, x), 1e-15)
        move -= .75*radial[:, None]*x + .125*slopes
    elif name == 'SARCOS':
        # Clip the norm of each local slope and its bias compensation
        # at the within-task upper quartile, keeping the center fixed.
        energy = np.sqrt(dot(slopes, slopes)+dot(x, slopes)**2).reshape(g.T, -1)
        cap = np.quantile(energy, .75, axis=1, keepdims=True)
        ratio = np.minimum(1., cap/np.maximum(energy, 1e-15))
        move = (ratio.ravel()-1)[:, None]*slopes
    else:
        raise ValueError(name)
    d = np.column_stack((move, -dot(x, move)))/scale
    if not np.isfinite(d).all():
        raise FloatingPointError('Nonfinite local proposal')
    return d


def candidates(g, b, d):
    """Share proposal construction and edge distances across all penalties."""
    for step in STEPS:
        c = b.copy()
        c[g.T:] += step*d
        yield step, c, g.dist(c)


def refine(g, p, pair, initial, options, rate):
    """The full, unsmoothed target decides both acceptance and backtracking."""
    a, b = pair
    alpha = 0.
    for step, candidate, distances in options:
        value, _ = objective(g, a, candidate, p, dist=distances)
        if value < initial:
            alpha, b = step, candidate
            break
    info = {}
    theta, h = fit(g, p, initial_pair=(a, b), rate=rate, diagnostics=info, keep_distances=True)
    if alpha:
        h = np.r_[initial, h]
    if h[0] != initial or not np.isfinite(h).all() or np.any(np.diff(h) > 0):
        raise ArithmeticError('Invalid target objective history')
    return theta, h, info['edge_distances'], alpha


def select(g, val, truth, means, name):
    """Compare two training procedures with independent and shared choices."""
    trials, fits, starts, costs = {}, {}, [], []
    q = queries(g, val)
    rate = RATES[name]
    energy = g.y@g.y
    local = g.i >= g.T
    graphs = (g, g.with_power(.5))
    for profile, (kind, base, width, reg) in enumerate(settings(name, len(g.xs[0]))):
        a, b = (river_start(g, base, kind == 'lag') if name == 'RF1' else
                correct(g, tangent_start(g, base, width, reg)[0]))
        starts.append(parameters(g, a, b))
        costs.append(score(starts[-1], q, means, truth))
        # Evaluate a shorter step only if some candidate needs it. Reuse
        # both its coefficients and its edge distances when trials agree.
        options = iter(tee(candidates(g, b, direction(g, a, b, name)),
                           len(graphs)*len(STRENGTHS)))
        dist = g.dist(b)
        length = dist[local]
        for graph in graphs:
            norm = graph.fusion_norm(dist)
            if min(norm, energy) <= 0:
                raise ValueError('Expected positive response and fusion energy')
            for j, strength in enumerate(STRENGTHS):
                trial = 2*profile+j
                p = replace(base, fusion=strength*energy/norm, outer=3)
                initial, _ = objective(graph, a, b, p, dist=dist)
                for mode in MODES:
                    key = mode, trial, graph.p
                    proposals = next(options) if mode == 'anchor' else ()
                    theta, h, final, alpha = refine(graph, p, (a, b), initial, proposals, rate)
                    fits[key] = theta
                    trials[key] = dict(mode=mode, trial=trial, profile=profile, p=graph.p,
                        init=kind, width=width, reg=reg, ridge=p.ridge, local=p.local,
                        strength=strength, energy=energy, norm=norm, fusion=p.fusion,
                        factor=p.factor, l1=p.l1, rate=rate, inner=p.inner, outer=p.outer,
                        smooth=p.smooth, alpha=alpha, target_steps=len(h)-1-int(alpha > 0),
                        steps=len(h)-1, start_median_edge=np.median(length),
                        start_mean_edge=length.mean(), initial=h[0], final=h[-1],
                        history=' '.join(map(str, h.tolist())), val_start=costs[-1],
                        val_rmse=score(theta, q, means, truth),
                        **edge_ratios(length, final[local]))
    chosen = {}
    for mode in MODES:
        errors = np.array([[trials[mode,j,p]['val_rmse'] for p in POWERS] for j in range(4)])
        shared = errors.mean(1).argmin()
        for k, power in enumerate(POWERS):
            chosen[mode, 'independent', power] = errors[:, k].argmin()
            chosen[mode, 'joint', power] = shared
    return trials, fits, starts, chosen, int(np.argmin(costs))


def run(x, y, name, seed, n):
    g, val, truth, test, targets, means = split(x, y, name, seed, n)
    trials, fits, starts, chosen, best = select(g, val, truth, means, name)
    query = queries(g, test)
    meta = dict(dataset=name, seed=seed, ntrain=n, nval=200, ntest=200)
    controls = [score(theta, query, means, targets) for theta in starts]
    errors, rows = {}, []
    for (mode, policy, power), idx in chosen.items():
        key = mode, idx, power
        t = trials[key]
        if key not in errors:
            errors[key] = score(fits[key], query, means, targets)
        rows.append(dict(**meta, policy=policy, **t, test_rmse=errors[key],
                         start_rmse=controls[t['profile']], selected_start=best,
                         selected_start_rmse=controls[best]))
    return rows, [dict(**meta, **t) for t in trials.values()]


RUNNERS = {'v9': power9.run, 'v10': run}


def study(folder, cache, name, versions):
    folder.mkdir(parents=True, exist_ok=True)
    xs, ys = load('SARCOS_full' if name == 'SARCOS' else name, cache)
    if not all(np.array_equal(xs[0], x) for x in xs):
        raise ValueError('Expected shared designs')
    x, y = xs[0], np.column_stack(ys)
    for version in versions:
        main, log = folder/f'{name}_{version}.csv', folder/f'{name}_{version}_trials.csv'
        if main.exists() or log.exists():
            raise FileExistsError('Choose fresh output paths')
        rows, logs = [], []
        for n in SIZES:
            for seed in SEEDS:
                results, trials = RUNNERS[version](x, y, name, seed, n)
                rows.extend(results)
                logs.extend(trials)
                print(name, version, n, seed, flush=True)
        save(main, rows)
        save(log, logs)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('name', choices=NAMES)
    parser.add_argument('--out', type=Path, default=Path('results/power/v10'))
    parser.add_argument('--cache', default='.cache')
    parser.add_argument('--versions', choices=RUNNERS, nargs='+', default=list(RUNNERS))
    args = parser.parse_args()
    study(args.out, args.cache, args.name, args.versions)
