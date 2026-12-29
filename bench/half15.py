"""MMTPL column scaling with exact graph powers and v14 short controls. See half15.md."""
from argparse import ArgumentParser
from dataclasses import replace
from itertools import product, tee
from pathlib import Path

import numpy as np

from audit_half import group
from audit_tuning import check, read
from factor_scale import scales
from fast_models import fit, objective, parameters, queries
from power11 import (KEYS, NAMES, POWERS, RATES, STRENGTHS, candidates, data,
                     direction, evaluate, guarded, projected, split)
from power14 import choose_start, history, sequence
from tune import save

SEEDS = range(1530270, 1530290)
SIZES = (100, 200)
MODES = ('short', 'scaled')
POLICIES = ('independent', 'shared')


def column_mass(g, b, *, distances=None):
    """Allocate exact fusion cost to features, counting every graph edge once."""
    check(g.method == 'MMTPL' and g.p in POWERS, 'Expected an MMTPL graph')
    d = g.dist(b) if distances is None else distances
    if g.p == .5:
        mass = g.half_weights*np.sqrt(d)
        mass *= mass.sum()  # Both task and sample edges enter this normalization.
    else:
        mass = g.w*d
    q = np.zeros(g.d)
    for i in range(0, len(d), 4096):
        block = slice(i, i+4096)
        delta = b[g.i[block]]-b[g.j[block]]
        # Fused edges stay fused under column scaling.
        delta /= np.where(d[block] > 0, d[block], 1.)[:, None]
        q += mass[block] @ (delta*delta)
    return q


def rescale(g, a, b, cfg):
    """Minimize a separable tangent bound. Accept only at fixed coefficients."""
    check(np.isfinite([cfg.factor, cfg.fusion, cfg.l1]).all() and
          min(cfg.factor, cfg.fusion, cfg.l1) >= 0, 'Invalid penalty')
    check(g.method == 'MMTPL' and g.p in POWERS, 'Expected an MMTPL graph')
    a, b = np.asarray(a, float), np.asarray(b, float)
    check(a.shape == (g.T, g.d) and b.shape == (g.T+g.n, g.d) and
          np.isfinite(a).all() and np.isfinite(b).all(), 'Invalid factors')
    old, distances = objective(g, a, b, cfg)
    check(np.isfinite(old), 'Nonfinite starting objective')
    u = cfg.factor*np.linalg.norm(a, axis=0)
    v = cfg.l1*np.abs(b).sum(axis=0)
    c = scales(u, v, cfg.fusion*column_mass(g, b, distances=distances), 1)
    pair = a*c, b/c
    new = objective(g, *pair, cfg)[0]
    if (np.isfinite(new) and new <= old and
            np.allclose(parameters(g, *pair), parameters(g, a, b), rtol=1e-10, atol=1e-11)):
        return pair
    return a, b


def choices(rows):
    """Select separately and at a common strength using only validation errors."""
    for mode in MODES:
        costs = np.array([[float(rows[mode, p, j]['validation']) for p in POWERS]
                          for j in range(len(STRENGTHS))])
        shared = int(costs.mean(axis=1).argmin())
        for p, best in zip(POWERS, costs.argmin(axis=0), strict=True):
            yield mode, p, 'independent', int(best)
            yield mode, p, 'shared', shared


def train(g, val, truth, means, name):
    q = queries(g, val)
    base, (a, b), assignment, scores = choose_start(g, name, q, means, truth)
    energy, dist = g.y@g.y, g.dist(b)
    check(energy > 0, 'Degenerate response')
    log, fits = {}, {}
    graphs = (g, g.with_power(.5))
    if name == 'RF1':
        delta = guarded(g, direction(g, a, b, name))[0]
        moves = iter(tee(candidates(g, b, delta), len(graphs)*len(STRENGTHS)))
    for graph in graphs:
        norm = graph.fusion_norm(dist)
        check(norm > 0, 'Degenerate graph')
        if name == 'SARCOS':
            delta = projected(graph, a, b, dist, base.smooth)
            moves = iter(tee(candidates(g, b, delta), len(STRENGTHS)))
        for j, frac in enumerate(STRENGTHS):
            cfg = replace(base, fusion=frac*energy/norm, outer=3)
            first = objective(graph, a, b, cfg, dist=dist)[0]
            seed, alpha = b, 0.
            for step, candidate, length in next(moves):
                if objective(graph, a, candidate, cfg, dist=length)[0] < first:
                    seed, alpha = candidate, step
                    break
            for mode in MODES:
                key = mode, graph.p, j
                pair = (a, seed) if mode == 'short' else rescale(graph, a, seed, cfg)
                theta, h = fit(graph, cfg, initial_pair=pair, rate=RATES[name])
                fits[key] = theta
                log[key] = dict(mode=mode, p=graph.p, trial=j, energy=energy,
                                norm=norm, fusion=cfg.fusion, step=alpha, initial=first,
                                history=sequence(h), prior=sequence(scores.flat),
                                assignment=sequence(assignment),
                                validation=evaluate(theta, q, means, truth)['rmse'])
    return log, fits


def run(x, y, name, n, seed):
    g, val, truth, test, targets, means = split(x, y, name, seed, n)
    log, fits = train(g, val, truth, means, name)
    decisions = list(choices(log))
    query = queries(g, test)
    meta = dict(dataset=name, ntrain=n, seed=seed)
    results, seen = [], {}
    for mode, p, policy, j in decisions:
        key = mode, p, j
        if key not in seen:
            seen[key] = evaluate(fits[key], query, means, targets)
        results.append(dict(**meta, mode=mode, p=p, policy=policy, trial=j, **seen[key]))
    return [dict(**meta, **r) for r in log.values()], results


def experiment(name, cache, out):
    out.mkdir(parents=True, exist_ok=True)
    paths = [out/f'{name}_{k}.csv' for k in ('trials', 'tests')]
    if any(p.exists() for p in paths):
        raise FileExistsError('Use new output paths')
    x, y = data(name, cache)
    tables = [], []
    for n, seed in product(SIZES, SEEDS):
        for rows, block in zip(tables, run(x, y, name, n, seed), strict=True):
            rows.extend(block)
        if seed % 5 == 4:
            print(name, n, seed, flush=True)
    for path, rows in zip(paths, tables, strict=True):
        save(path, rows)


def verify(trials, tests, *, tasks=None):
    log, scores, common, losses, repeats = {}, {}, {}, {}, {}
    fields = {'dataset', 'ntrain', 'seed', 'mode', 'p', 'trial'}
    for r in trials:
        mode, p, j = r['mode'], float(r['p']), int(r['trial'])
        key = mode, p, j
        check(r.keys() == fields | {'energy', 'norm', 'fusion', 'step', 'initial', 'history',
                                    'prior', 'assignment', 'validation'}
              and mode in MODES and p in POWERS and j in (0, 1) and key not in log
              and 0 <= float(r['validation']) < np.inf, 'Malformed trial')
        for k in ('prior', 'assignment', 'energy'):
            check(common.setdefault(k, r[k]) == r[k], 'Mismatched prior')
        e, norm, first = (float(r[k]) for k in ('energy', 'norm', 'initial'))
        check(0 < e < np.inf and 0 < norm < np.inf and 0 < first < np.inf
              and norm == common.setdefault(('norm', p), norm)
              and float(r['fusion']) == STRENGTHS[j]*e/norm
              and np.isclose(first, common.setdefault(j, first), atol=1e-12, rtol=1e-12),
              'Fusion normalization')
        step = float(r['step'])
        check(step in (0., .25, .5, 1.) and step == common.setdefault((p, j), step),
              'Different initial proposals')
        losses[key] = history(r['history'], 4)
        log[key] = r
    check(len(log) == len(tests) == 8, 'Wrong split coverage')
    prior = np.array(common['prior'].split(), float).reshape(3, -1)
    check(prior.size and (tasks is None or prior.shape[1] == tasks)
          and np.isfinite(prior).all() and (prior >= 0).all()
          and sequence(prior.argmin(axis=0)) == common['assignment'], 'Invalid start')
    for p, j in product(POWERS, (0, 1)):
        short = losses['short', p, j][0]
        first = float(log['short', p, j]['initial'])
        check(losses['scaled', p, j][0] <= short and
              (short < first if common[p, j] else short == first), 'Invalid scaling or proposal')
    decisions = {(a, b, c): j for a, b, c, j in choices(log)}
    for r in tests:
        key = r['mode'], float(r['p']), r['policy']
        target = key[:2]+(int(r['trial']),)
        vals = tuple(float(r[k]) for k in KEYS)
        check(r.keys() == fields | {'policy', *KEYS} and key not in scores and
              key in decisions and decisions[key] == target[2] and
              all(0 <= v < np.inf for v in vals) and repeats.setdefault(target, vals) == vals,
              'Invalid test record')
        scores[key] = r
    return scores, losses


def summarize(name, n, runs):
    for policy, metric, p in product(POLICIES, KEYS, POWERS):
        def values(mode, power):
            return np.array([float(s[mode, power, policy][metric]) for s, _ in runs])

        short, new, other = values('short', p), values('scaled', p), values('scaled', 1.5-p)
        yield dict(dataset=name, ntrain=n, policy=policy, metric=metric, p=p, n=len(runs),
                   short=short.mean(), scaled=new.mean(), delta=(new-short).mean(),
                   wins=sum(new < short), vs_other=sum(new < other), ties=sum(new == other),
                   diff_sd=(new-other).std(ddof=1))


def audit(folder, cache=None):
    summary, diagnostics = [], []
    for name in NAMES:
        trials, tests = [group(read(folder/f'{name}_{k}.csv')) for k in ('trials', 'tests')]
        check(trials.keys() == tests.keys() == set(product([name], SIZES, SEEDS)), 'Wrong splits')
        if cache is not None:
            x, y = data(name, cache)
        for n in SIZES:
            runs = []
            for seed in SEEDS:
                key = name, n, seed
                rows = trials[key], tests[key]
                runs.append(verify(*rows, tasks=8 if name == 'RF1' else 7))
                if cache is not None and seed == SEEDS[0]:
                    for block, expected in zip(run(x, y, *key), rows, strict=True):
                        check([{k: str(v) for k, v in r.items()} for r in block] == expected,
                              f'Replay mismatch for {key}')
            summary.extend(summarize(name, n, runs))
            for p in POWERS:
                ratios = np.array([[h['scaled', p, j][k]/h['short', p, j][k] for k in (0, -1)]
                                   for _, h in runs for j in (0, 1)])
                diagnostics.append(dict(dataset=name, ntrain=n, p=p, fits=len(ratios),
                                        post_scale=ratios[:, 0].mean(), final=ratios[:, 1].mean(),
                                        reduced=sum(ratios[:, 1] < 1)))
    for label, rows in [('summary', summary), ('objectives', diagnostics)]:
        path = folder/f'{label}.csv'
        if path.exists():
            check(read(path) == [{k: str(v) for k, v in r.items()} for r in rows], 'Bad summary')
        else:
            save(path, rows)
    print('Validated paired powers, scaling trajectories and selections.' +
          (' Replayed first seeds.' if cache is not None else ''))


def small():
    from factor_scale import equilibrate
    from power14 import train as reference

    rng = np.random.default_rng(45)
    seed, n = 4, 20
    x, y = rng.normal(size=(400+n, 16)), rng.normal(size=(400+n, 2))
    altered = y.copy()
    altered[np.random.default_rng(seed).permutation(len(y))[:200]] += 50.
    for name in NAMES:
        g, v, truth, _, _, means = split(x, y, name, seed, n)
        cfg, (a, b), _, _ = choose_start(g, name, queries(g, v), means, truth)
        b[g.j[-1]] = b[g.i[-1]]  # Exactly fused local edge.
        for graph in (g, g.with_power(.5)):
            mass = column_mass(graph, b)
            cost = graph.fusion_norm(graph.dist(b))
            np.testing.assert_allclose(mass.sum(), cost)
            np.testing.assert_array_equal(column_mass(graph, b*0), np.zeros(g.d))
            for _ in range(10):
                c = np.exp(rng.normal(size=g.d))
                check(graph.fusion_norm(graph.dist(b/c)) <= .5*(cost+mass@(c**-2)),
                      'Fusion bound')
            pair = rescale(graph, a, b, cfg)
            np.testing.assert_allclose(parameters(g, *pair), parameters(g, a, b), atol=1e-12)
            check(objective(graph, *pair, cfg)[0] < objective(graph, a, b, cfg)[0],
                  'No scaling improvement')
            if graph.p == 1.:
                for one, two in zip(pair, equilibrate(g, cfg, (a, b), center=False), strict=True):
                    np.testing.assert_allclose(one, two, rtol=1e-11, atol=1e-12)
        log, tests = run(x, y, name, n, seed)
        verify(log, tests)
        changed, held = run(x, altered, name, n, seed)
        check(log == changed and all(h['rmse'] > r['rmse']+40 and h['trial'] == r['trial']
              for h, r in zip(held, tests, strict=True)), 'Test isolation')
        ref, _ = reference(g, v, truth, means, name, short_only=True)
        for r, baseline in zip((r for r in log if r['mode'] == 'short'), ref, strict=True):
            prefix = sequence([r['initial']])+' ' if r['step'] else ''
            check(prefix+r['history'] == baseline['history'] and
                  r['validation'] == baseline['short'], 'v14 short mismatch')
        for edit in (dict(fusion=0.), dict(history='1 2'), dict(validation=np.nan)):
            with np.testing.assert_raises(ValueError):
                verify([dict(log[0], **edit), *log[1:]], tests)
        with np.testing.assert_raises(ValueError):
            verify(log, [dict(tests[0], trial=1-tests[0]['trial']), *tests[1:]])
    print('Fusion bounds, fixed predictions, v14 parity, isolation and rejection checks passed.')


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--run', choices=NAMES)
    mode.add_argument('--audit', action='store_true')
    mode.add_argument('--replay', action='store_true')
    mode.add_argument('--check', action='store_true')
    parser.add_argument('--cache', default='.cache')
    parser.add_argument('--out', type=Path, default=Path('results/half15'))
    args = parser.parse_args()
    if args.run:
        experiment(args.run, args.cache, args.out)
    elif args.check:
        small()
    else:
        audit(args.out, args.cache if args.replay else None)
