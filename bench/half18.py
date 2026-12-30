"""Matched MMTPL exponent schedules with a fixed endpoint guard. See half18.md."""
from argparse import ArgumentParser
from dataclasses import replace
from itertools import product
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist
from scipy.special import softmax

import half15
import river15
from audit_tuning import check, read
from fast_models import Graph, fit, native_predict, objective, parameters, queries
from half_pair import score
from power14 import (KEYS, NAMES, RATES, STRENGTHS, correct, data, evaluate, history,
                     priors, sequence, split)
from tune import save

SIZES = (100, 200)
SEEDS = range(1830270, 1830290)
PATHS = {'one': (1., 1., 1.), 'half': (.5, .5, .5), 'path': (1., .75, .5)}
OLD = {'v15_one': 1., 'v15_half': .5}
ARMS = (*OLD, 'warm', *PATHS)


class Bridge(Graph):
    """Reuse the original graph at the intermediate directed power 3/4."""
    def __init__(self, g):
        check(g.method == 'MMTPL' and g.p == 1. and g._active is None,
              'Expected a full MMTPL graph with p = 1')
        self.__dict__.update(vars(g))
        self.p = .75
        self.mass = 2*(self.w/2)**self.p
        self.linear = g

    def fusion_norm(self, dist):
        return (self.mass @ dist**self.p)**(1/self.p)

    def laplacian(self, dist, gamma, smooth):
        # Fold the extra derivative factors into effective linear edge weights.
        d = np.hypot(dist, smooth)
        linear = self.linear.with_power(1.)
        linear.w = self.mass * d**(self.p-1)
        scale = (self.mass @ d**self.p)**(1/self.p-1)
        return linear.laplacian(dist, gamma*scale, smooth)


def block_start(g, cfg):
    """Use a position kernel with quadratic velocity and linear acceleration terms."""
    x = g.xs[0]
    check(g.d == 22 and np.all(x[:, -1] == 1), 'Expected SARCOS features')
    z = x[:, :-1]
    q, v, acc = np.split(z, 3, axis=1)
    n, d = q.shape
    y = np.column_stack(g.ys)
    ridge = cfg.ridge*np.eye(g.d)
    ridge[-1, -1] *= .01
    base = np.linalg.solve(x.T@x+ridge, x.T@y)
    h, s, t = 1/(12*d), .05/d, .25/d
    k = np.exp(-h*cdist(q, q, 'sqeuclidean'))
    velocity = 1+s*(v@v.T)
    kernel = k*(velocity**2+t*(acc@acc.T))
    weights = np.linalg.solve(kernel+.025*np.eye(n), y-x@base)
    smooth = kernel@weights

    def moment(mat, u):
        return (mat @ (u[:, :, None]*weights[:, None, :]).reshape(n, -1)).reshape(n, d, g.T)

    slopes = np.concatenate([2*h*(moment(kernel, q)-smooth[:, None, :]*q[:, :, None]),
                             2*s*moment(k*velocity, v), t*moment(k, acc)], axis=1)
    bias = smooth-np.einsum('nd,ndt->nt', z, slopes)
    local = np.concatenate([slopes, bias[:, None, :]], axis=1).transpose(2, 0, 1)
    a = np.sqrt(np.abs(base.T)+.1)
    b = np.vstack((base.T/a, (local/a[:, None, :]).reshape(-1, g.d)))
    return correct(g, (a, b))


def warm(g, name, q, means, truth):
    """Blend coefficients in prediction units, then refactor once."""
    check(name in NAMES and g.equal and all(x is g.xs[0] for x in g.xs),
          'Expected a shared training design')
    configs, pairs = zip(*priors(g, name))
    fourth = block_start(g, configs[0]) if name == 'SARCOS' else river15.initialize(g)[1]
    errors = []
    nodes = np.r_[np.arange(g.T), g.task]
    terms = []
    for a, b in (*pairs, fourth):
        pred = native_predict(parameters(g, a, b), q).reshape(g.T, -1)
        errors.append(np.sqrt(np.mean((pred+means[:, None]-truth)**2, axis=1)))
        terms.append(a[nodes]*b)
    errors = np.asarray(errors)
    weights = blend_weights(errors)
    combined = np.einsum('ij,ijd->jd', weights[:, nodes], np.stack(terms))
    a = np.sqrt(np.abs(combined[:g.T])+.1)
    return configs[0], (a, combined/a[nodes]), errors, weights


def blend_weights(errors):
    check(np.isfinite(errors).all() and (errors >= 0).all(), 'Invalid prior scores')
    return softmax(-8*errors/np.maximum(errors.mean(axis=0), 1e-12), axis=0)


def schedule(g, base, pair, strength, arm, rate):
    """Run three equally budgeted steps with no validation or test inputs."""
    check(g.method == 'MMTPL' and g.p == 1. and g._active is None
          and arm in PATHS and np.isfinite(base.smooth) and base.smooth > 0,
          'Use a full linear-power MMTPL graph, a known schedule and positive smoothing')
    powers = PATHS[arm]
    graphs = {1.: g, .5: g.with_power(.5)}
    if arm == 'path':
        graphs[.75] = Bridge(g)
    target = graphs[powers[-1]]
    d = g.dist(pair[1])
    energy = g.y@g.y
    norms = [graphs[p].fusion_norm(d) for p in powers]
    check(np.isfinite([*norms, energy, strength]).all() and min(*norms, energy, strength) > 0,
          'Degenerate training problem')
    configs = [replace(base, fusion=strength*energy/norm, outer=1, smooth=base.smooth/(i+1))
               for i, norm in enumerate(norms)]
    losses = [objective(target, *pair, configs[-1], dist=d)[0]]
    proposed, stages = [], []
    for p, cfg in zip(powers, configs, strict=True):
        info = {}
        _, h = fit(graphs[p], cfg, initial_pair=pair, rate=rate,
                   diagnostics=info, keep_factors=True, keep_distances=True)
        stages.extend([h[0], h[-1]])
        value = h[-1] if p == target.p else objective(
            target, *info['pair'], configs[-1], dist=info['edge_distances'])[0]
        check(np.isfinite(value) and h[-1] <= h[0], 'Invalid objective')
        proposed.append(value)
        if value <= losses[-1]:
            pair = info['pair']
        losses.append(min(value, losses[-1]))
    trace = dict(powers=sequence(powers), norms=sequence(norms),
                 multipliers=sequence(c.fusion for c in configs), stages=sequence(stages),
                 proposed=sequence(proposed), endpoint=sequence(losses))
    return parameters(g, *pair), trace


def train(g, val, truth, means, name, *, controls=True):
    """With controls=False, fit only the continuation and its two strengths."""
    q = queries(g, val)
    base, pair, errors, weights = warm(g, name, q, means, truth)
    log, selected = [], {}
    if controls:
        previous, models = half15.train(g, val, truth, means, name)
        for arm, p in OLD.items():
            keys = [('scaled', p, j) for j in range(len(STRENGTHS))]
            best = min(keys, key=lambda k: previous[k]['validation'])
            selected[arm] = best[-1], models[best]
        selected['warm'] = -1, parameters(g, *pair)
    else:
        previous = {}
    meta = dict(energy=g.y@g.y, prior=sequence(errors.flat), weights=sequence(weights.flat))
    for arm in (PATHS if controls else ['path']):
        choices = []
        for j, strength in enumerate(STRENGTHS):
            theta, trace = schedule(g, base, pair, strength, arm, RATES[name])
            validation = score(theta, q, means, truth)
            log.append(dict(arm=arm, trial=j, **meta, **trace, validation=validation))
            choices.append((validation, j, theta))
        _, j, theta = min(choices, key=lambda r: r[0])
        selected[arm] = j, theta
    return log, selected, previous


def run(x, y, name, n, seed):
    g, val, truth, test, targets, means = split(x, y, name, seed, n)
    log, models, old = train(g, val, truth, means, name)
    q = queries(g, test)
    scores = [dict(arm=arm, trial=j, **evaluate(theta, q, means, targets))
              for arm, (j, theta) in models.items()]
    meta = dict(dataset=name, ntrain=n, seed=seed)
    return [[dict(**meta, **r) for r in rows] for rows in (old.values(), log, scores)]


def files(out, name):
    return [out/f'{name}_{tag}.csv' for tag in ('reference', 'trials', 'tests')]


def experiment(name, cache, out):
    out.mkdir(exist_ok=True, parents=True)
    paths = files(out, name)
    check(not any(p.exists() for p in paths), 'Use a new output directory')
    raw = data(name, cache)
    tables = [], [], []
    for n, seed in product(SIZES, SEEDS):
        for t, rows in zip(tables, run(*raw, name, n, seed), strict=True):
            t.extend(rows)
        if seed % 5 == 4:
            print(name, n, seed, flush=True)
    for path, rows in zip(paths, tables, strict=True):
        save(path, rows)


def verify(reference, trials, tests, tasks):
    check(len(reference) == 8 and len(trials) == 6 and len(tests) == 6,
          'Trial count')
    old = {(r['mode'], float(r['p']), int(r['trial'])): r for r in reference}
    check(set(old) == set(product(half15.MODES, half15.POWERS, (0, 1))), 'Reference grid')
    for (_, p, j), r in old.items():
        h = history(r['history'], 4)
        norm, energy = float(r['norm']), float(r['energy'])
        check(h[0] <= float(r['initial']) and 0 < norm < np.inf
              and float(r['fusion']) == STRENGTHS[j]*energy/norm
              and 0 <= float(r['validation']) < np.inf, 'Reference trajectory')
    winners = {'warm': -1}
    for mode, p, policy, trial in half15.choices(old):
        if mode == 'scaled' and policy == 'independent':
            winners['v15_one' if p == 1 else 'v15_half'] = trial
    errors = np.array(trials[0]['prior'].split(), float).reshape(4, tasks)
    weights = sequence(blend_weights(errors).flat)
    check(all(r['prior'] == sequence(errors[:3].flat) and
              r['assignment'] == sequence(errors[:3].argmin(axis=0)) for r in reference),
          'Mismatched warm candidates')
    energy = float(trials[0]['energy'])
    check(0 < energy < np.inf and all(float(r['energy']) == energy for r in reference),
          'Training response mismatch')
    norms, initials = {}, {}
    grid = {(r['arm'], int(r['trial'])): r for r in trials}
    check(set(grid) == set(product(PATHS, (0, 1))), 'Schedule grid')
    for (arm, j), row in grid.items():
        powers = PATHS[arm]
        check(row['prior'] == trials[0]['prior'] and row['weights'] == weights
              and row['powers'] == sequence(powers) and float(row['energy']) == energy
              and 0 <= float(row['validation']) < np.inf, 'Mismatched warm selection')
        values = history(row['endpoint'], 4)
        check(len(values) == 4 and np.isclose(values[0], initials.setdefault(j, values[0]),
              rtol=1e-12, atol=1e-12), 'Different initial objectives')
        nm, mult, stages, proposed = [np.array(row[k].split(), float)
                                     for k in ('norms', 'multipliers', 'stages', 'proposed')]
        check(len(nm) == len(mult) == len(proposed) == 3 and len(stages) == 6 and
              all(np.isfinite(t).all() and (t >= 0).all() for t in (nm, mult, stages, proposed)),
              'Missing or nonfinite steps')
        for i, p in enumerate(powers):
            check(0 < nm[i] == norms.setdefault(p, nm[i])
                  and mult[i] == STRENGTHS[j]*energy/nm[i], 'Penalty mismatch')
            first, last = stages[2*i:2*i+2]
            check(first >= last and values[i+1] == min(values[i], proposed[i]),
                  'Step or endpoint increase')
            if p == powers[-1]:
                check(first == values[i] and last == proposed[i], 'Wrong endpoint')
            elif i == 0:
                check(np.isclose(first, values[i], rtol=1e-12, atol=1e-12),
                      'Incorrect normalization')
        if arm == 'path':
            check(row['stages'].split()[:2] == grid['one', j]['stages'].split()[:2],
                  'First steps differ')
    for arm in PATHS:
        winners[arm] = min(range(2), key=lambda j: float(grid[arm, j]['validation']))
    check(tuple(r['arm'] for r in tests) == ARMS, 'Invalid test arms')
    for r in tests:
        check(int(r['trial']) == winners[r['arm']] and
              all(0 <= float(r[k]) < np.inf for k in KEYS), 'Selection mismatch')


def strings(table):
    return [{k: str(v) for k, v in row.items()} for row in table]


def summarize(name, n, runs):
    for metric in KEYS:
        values = {a: np.array([float(tests[i][metric]) for _, _, tests in runs])
                  for i, a in enumerate(ARMS)}
        for arm, val in values.items():
            delta = values['path'] - val
            yield dict(dataset=name, ntrain=n, metric=metric, arm=arm, count=len(val),
                       mean=val.mean(), sd=val.std(ddof=1), path_minus_arm=delta.mean(),
                       paired_sd=delta.std(ddof=1), median=np.median(delta),
                       wins=int((delta < 0).sum()), ties=int((delta == 0).sum()))


def losses(name, n, runs):
    for trial in range(len(STRENGTHS)):
        direct, path, rejected = [], [], []
        for _, records, _ in runs:
            rows = {r['arm']: r for r in records if int(r['trial']) == trial}
            h = history(rows['path']['endpoint'], 4)
            direct.append(history(rows['half']['endpoint'], 4)[-1])
            path.append(h[-1])
            rejected.append((np.array(rows['path']['proposed'].split(), float) > h[:-1]).sum())
        direct, path = np.array(direct), np.array(path)
        yield dict(dataset=name, ntrain=n, trial=trial, count=len(path),
                   ratio=(path/direct).mean(), wins=(path < direct).sum(),
                   ties=(path == direct).sum(), rejected=sum(rejected))


def audit(out, cache=None, create=False):
    from audit_half import group
    scores, training = [], []
    for name in NAMES:
        tables = [group(read(f)) for f in files(out, name)]
        check(all(set(t) == set(product([name], SIZES, SEEDS)) for t in tables),
              'Missing or unexpected splits')
        if cache is not None:
            raw = data(name, cache)
        for n in SIZES:
            runs = []
            for seed in SEEDS:
                key = name, n, seed
                rows = [t[key] for t in tables]
                verify(*rows, tasks=7 if name == 'SARCOS' else 8)
                if cache is not None and seed == SEEDS[0]:
                    check([strings(t) for t in run(*raw, *key)] == rows, 'Replay mismatch')
                runs.append(rows)
            scores.extend(summarize(name, n, runs))
            training.extend(losses(name, n, runs))
    outputs = [(out/'summary.csv', scores), (out/'objectives.csv', training)]
    if create:
        check(not any(p.exists() for p, _ in outputs), 'Summary already exists')
        for path, table in outputs:
            save(path, table)
    for path, table in outputs:
        check(read(path) == strings(table), 'Inconsistent summary')
    print('Checked graph schedules, endpoint guards, decisions and paired scores.' +
          (' Replayed first seeds.' if cache else ''))


def small():
    rng = np.random.default_rng(183)
    n, seed = 14, 8
    for name, d, tasks in [('SARCOS', 21, 7), ('RF1', 64, 8)]:
        x, y = rng.normal(size=(n+400, d)), rng.normal(size=(n+400, tasks))
        g, v, truth, _, _, means = split(x, y, name, seed, n)
        bridge = Bridge(g)
        b = rng.normal(size=(g.n+g.T, g.d))
        direction = rng.normal(size=b.shape)
        b[g.i[-1]] = b[g.j[-1]]
        dist = g.dist(b)
        directed = np.repeat(.5*g.w*dist, 2)
        np.testing.assert_allclose(bridge.fusion_norm(dist), np.linalg.norm(directed, ord=.75))
        matrix, degree = bridge.laplacian(dist, 1., .05)
        np.testing.assert_allclose(matrix.diagonal(), degree)

        def smooth(t):
            return bridge.fusion_norm(np.hypot(g.dist(b+t*direction), .05))

        numeric = (smooth(1e-6)-smooth(-1e-6))/2e-6
        np.testing.assert_allclose(numeric, np.sum((matrix@b)*direction), rtol=2e-6)
        rows = run(x, y, name, n, seed)
        verify(*rows, tasks)
        _, chosen, _ = train(g, v, truth, means, name, controls=False)
        check(tuple(chosen) == ('path',), 'Unexpected controls')
        _, _, _, test, targets, _ = split(x, y, name, seed, n)
        j, theta = chosen['path']
        result = evaluate(theta, queries(g, test), means, targets)
        check(rows[-1][-1]['trial'] == j and all(rows[-1][-1][k] == result[k] for k in KEYS),
              'Direct mode mismatch')
        altered = y.copy()
        altered[np.random.default_rng(seed).permutation(len(y))[:200]] += 50.
        new = run(x, altered, name, n, seed)
        check(new[:2] == rows[:2] and all(t['trial'] == r['trial'] and t['rmse'] > r['rmse']+40
              for t, r in zip(new[-1], rows[-1], strict=True)), 'Held-out responses affected fit')
        ref, trials, tests = rows
        for edit in (dict(weights=''), dict(powers='1 1 1'), dict(endpoint='1 2 3 4'),
                     dict(stages='nan'), dict(proposed='1 1 1'), dict(validation=np.nan)):
            with np.testing.assert_raises(ValueError):
                verify(ref, trials[:-1]+[dict(trials[-1], **edit)], tests, tasks)
        with np.testing.assert_raises(ValueError):
            verify(ref, trials, tests[:-1]+[dict(tests[-1], trial=1-tests[-1]['trial'])], tasks)
    print('Directed penalty, gradient, validation isolation, direct path and audit checks passed.')


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=Path('results/half18'))
    parser.add_argument('--cache', default='.cache')
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--run', choices=NAMES)
    for flag in ('check', 'summarize', 'audit', 'replay'):
        mode.add_argument('--'+flag, action='store_true')
    args = parser.parse_args()
    if args.run:
        experiment(args.run, args.cache, args.out)
    elif args.check:
        small()
    else:
        audit(args.out, args.cache if args.replay else None, args.summarize)
