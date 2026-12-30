"""MMTPL task-specific warm starts and validation checkpoints. See power14.md."""
from argparse import ArgumentParser
from dataclasses import replace
from itertools import product, tee
from pathlib import Path
from time import process_time_ns

import numpy as np

import power13 as old
import power13_audit as prior_audit
from audit_half import group
from audit_tuning import check, read
from fast_models import fit, native_predict, objective, parameters, queries
from half_pair import score as validation_rmse
from power11 import (KEYS, NAMES, POWERS, RATES, SIZES, STRENGTHS, candidates, correct,
                     data, differences, direction, evaluate, guarded, profiles, projected,
                     river_start, split, tangent_start)
from tune import save

SEEDS = range(1440270, 1440290)
STAGES = ('start', 'short', 'extended')
POLICIES = (*STAGES, 'early', 'selected')


def priors(g, name):
    """Use the original two priors and one alternative regularization."""
    for i in range(2):
        _, base, pair, _ = next(r for r in profiles(g, name, i) if 'v11' in r[3])
        yield base, pair
    n = len(g.xs[0])
    if name == 'SARCOS':
        yield base, correct(g, tangent_start(g, base, 4., .025)[0])
    else:
        p = replace(base, ridge=n*.025, local=1.)
        yield p, river_start(g, p, True) if n < 256 else differences(g, p)


def choose_start(g, name, query, means, truth, *, conservative=False):
    """Select complete task blocks. All subsequent updates use the joint graph."""
    configs, pairs = zip(*priors(g, name))
    errors, losses = [], []
    for pair in pairs:
        pred = native_predict(parameters(g, *pair), query).reshape(g.T, -1)
        err = pred + means[:, None] - np.asarray(truth)
        errors.append(np.sqrt(np.mean(err**2, axis=1)))
        if conservative:
            losses.append(err**2)
    check(np.isfinite(errors).all(), 'Invalid warm validation')
    assignment = np.argmin(errors, axis=0)
    if conservative:
        # Switch from the best whole prior only for a clear paired gain.
        shared = np.argmin(np.mean(errors, axis=1))
        gain = losses[shared]-np.stack(losses)[assignment, np.arange(g.T)]
        if gain.shape[1] < 2:
            raise ValueError('Need at least two validation examples')
        se = gain.std(axis=1, ddof=1)/np.sqrt(gain.shape[1])
        assignment = np.where(gain.mean(axis=1) > se, assignment, shared)
    a, b = map(np.stack, zip(*pairs))
    nodes = np.r_[np.arange(g.T), g.task]
    pair = a[assignment, np.arange(g.T)], b[assignment[nodes], np.arange(len(nodes))]
    return configs[0], pair, assignment, np.array(errors)


def choose(scores):
    """Prefer the earlier checkpoint in a tie, then the weaker penalty."""
    best = int(np.argmin(scores[1:3]))
    early = int(np.argmin([scores[0], scores[1+best]]))
    selected = int(np.argmin([scores[0], scores[1+best], scores[3]]))
    return dict(zip(POLICIES, (0, 1, 2, early, selected)))


def train(g, val, truth, means, name, *, short_only=False, conservative=False):
    """Promote one of two short runs per exponent. No test inputs here."""
    q = queries(g, val)
    base, (a, b), assignment, errors = choose_start(
        g, name, q, means, truth, conservative=conservative)
    start = parameters(g, a, b)

    def cost(theta):
        # A contiguous window can have constant tasks. RMSE remains defined.
        return validation_rmse(theta, q, means, truth)

    raw = cost(start)  # NumPy stops jointly across all queries.
    energy, dist = g.y@g.y, g.dist(b)
    check(energy > 0, 'No response energy')
    trials, chosen = [], {}
    if name == 'RF1':
        delta = guarded(g, direction(g, a, b, name))[0]
        moves = iter(tee(candidates(g, b, delta), 4))
    for graph in (g, g.with_power(.5)):
        norm = graph.fusion_norm(dist)
        check(norm > 0, 'No graph energy')
        if name == 'SARCOS':
            delta = projected(graph, a, b, dist, base.smooth)
            moves = iter(tee(candidates(g, b, delta), 2))
        short = []
        for j, strength in enumerate(STRENGTHS):
            cfg = replace(base, fusion=strength*energy/norm, outer=3)
            initial = objective(graph, a, b, cfg, dist=dist)[0]
            seed, alpha = b, 0.
            for step, candidate, length in next(moves):
                if objective(graph, a, candidate, cfg, dist=length)[0] < initial:
                    seed, alpha = candidate, step
                    break
            info = {}
            theta, hist = fit(graph, cfg, initial_pair=(a, seed), rate=RATES[name],
                              keep_factors=True, diagnostics=info)
            if alpha:
                hist = np.r_[initial, hist]
            check(hist[0] == initial and np.all(np.diff(hist) <= 0), 'Invalid short trajectory')
            row = dict(p=graph.p, trial=j, strength=strength, energy=energy, norm=norm,
                       fusion=cfg.fusion, step=alpha, history=sequence(hist),
                       assignment=sequence(assignment), prior_scores=sequence(errors.flat),
                       start=raw, short=cost(theta), extended='', continuation='')
            trials.append(row)
            short.append((row, theta, cfg, info['pair'], hist[-1]))
        winner, middle, cfg, pair, last = min(short, key=lambda item: item[0]['short'])
        if short_only:
            chosen[graph.p, 'short'] = ('short', winner['trial'], winner['short'], middle)
            continue
        final, hist = fit(graph, replace(cfg, outer=6, smooth=cfg.smooth/4),
                          initial_pair=pair, rate=.25)
        check(hist[0] == last and np.all(np.diff(hist) <= 0), 'Invalid continuation')
        winner.update(extended=cost(final), continuation=sequence(hist))
        values = [raw, *(r[0]['short'] for r in short), winner['extended']]
        for policy, index in choose(values).items():
            tag = STAGES[index]
            chosen[graph.p, policy] = (tag, -1 if not index else winner['trial'],
                                        winner[tag], (start, middle, final)[index])
    return trials, chosen


def sequence(values):
    return ' '.join(str(float(v)) for v in values)


def run(x, y, name, n, seed):
    g, val, truth, test, targets, means = split(x, y, name, seed, n)
    durations = {}
    for mode in (('v13', 'v14') if seed % 2 == 0 else ('v14', 'v13')):
        tic = process_time_ns()
        if mode == 'v13':
            log, fits, starts = old.train(g, val, truth, means, name)
            choices = list(old.decisions(log))
        else:
            trace, chosen = train(g, val, truth, means, name)
        durations[mode+'_ns'] = process_time_ns()-tic
    q = queries(g, test)
    cache = {}

    def score(theta):
        key = id(theta)
        if key not in cache:
            cache[key] = evaluate(theta, q, means, targets)
        return cache[key]

    meta = dict(dataset=name, ntrain=n, seed=seed)
    tests, reference = [], []
    for (p, policy), (stage, trial, value, theta) in chosen.items():
        tests.append(dict(**meta, p=p, policy=policy, stage=stage, trial=trial,
                          validation=value, **score(theta)))
    for r in choices:
        raw = score(starts[r['best']])
        reference.append(dict(**meta, **r, **score(fits[r['trial'], r['p']]),
                              **{'start_'+k: raw[k] for k in KEYS}))
    return dict(trials=[dict(**meta, **r) for r in trace], tests=tests,
                reference=reference, baseline=[dict(**meta, **r) for r in log.values()],
                timing=[dict(**meta, **durations)])


def experiment(name, cache, folder):
    folder.mkdir(parents=True, exist_ok=True)
    if list(folder.glob(name+'_*.csv')):
        raise FileExistsError('Use a new directory')
    x, y = data(name, cache)
    run(x, y, name, 100, 1439200)  # untimed warm-up
    logs = {}
    for n in SIZES:
        for seed in SEEDS:
            for label, block in run(x, y, name, n, seed).items():
                logs.setdefault(label, []).extend(block)
        for k, rows in logs.items():
            save(folder/(name+'_'+k+'.csv'), rows)
        print(name, n, 'done', flush=True)


def history(value, limit):
    h = np.array(value.split(), float)
    check(1 <= len(h) <= limit and np.isfinite(h).all() and np.all(h >= 0)
          and np.all(np.diff(h) <= 0), 'Invalid objective history')
    return h


def verify(name, n, trials, tests, baseline, reference, timing):
    old_choices = prior_audit.verify(name, n, baseline, reference)
    check(len(timing) == 1 and all(int(timing[0][k+'_ns']) > 0 for k in ('v13', 'v14')),
          'Invalid timing')
    grid, scored, shared = {}, {}, {}
    check(len(trials) == 4, 'Missing trial')
    tasks = len(trials[0]['assignment'].split())
    if n in SIZES:
        check(tasks == (8 if name == 'RF1' else 7), 'Wrong task count')
    meta = {'dataset', 'ntrain', 'seed', 'p', 'trial'}
    for r in trials:
        idx, power = int(r['trial']), float(r['p'])
        check(r.keys() == meta | {'strength', 'energy', 'norm', 'fusion', 'step', 'history',
              'assignment', 'prior_scores', 'start', 'short', 'extended', 'continuation'}
              and idx in (0, 1) and power in POWERS and (idx, power) not in grid, 'Trial key')
        grid[idx, power] = r
        scores = np.array(r['prior_scores'].split(), float).reshape(3, tasks)
        check(np.isfinite(scores).all() and np.min(scores) >= 0 and
              sequence(scores.argmin(axis=0)) == r['assignment'], 'Warm decision')
        for key in ('energy', 'start', 'assignment', 'prior_scores'):
            check(shared.setdefault(key, r[key]) == r[key], 'Unmatched prior')
        energy, norm = float(r['energy']), float(r['norm'])
        check(0 < energy < np.inf and 0 < norm < np.inf and energy == float(baseline[0]['energy'])
              and shared.setdefault(('norm', power), norm) == norm and float(r['strength']) == STRENGTHS[idx]
              and float(r['fusion']) == STRENGTHS[idx]*energy/norm, 'Unmatched fusion')
        step = float(r['step'])
        h = history(r['history'], 4+int(step > 0))
        check(step in (0., .25, .5, 1.) and (not step or len(h) > 1 and h[1] < h[0])
              and np.isclose(shared.setdefault(('initial', idx), h[0]), h[0], rtol=1e-12, atol=1e-12)
              and prior_audit.valid(r, ['start', 'short']), 'Invalid initial step or score')
    decisions, ratios = {}, {}
    for power in POWERS:
        runs = [grid[i, power] for i in (0, 1)]
        win = min(runs, key=lambda r: float(r['short']))
        for r in runs:
            if r is not win:
                check(r['extended'] == r['continuation'] == '', 'Wrong promotion')
        h = history(win['continuation'], 7)
        check(h[0] == float(win['history'].split()[-1]) > 0 and prior_audit.valid(win, ['extended']),
              'Continuation mismatch')
        ratios[power] = h[-1]/h[0]
        values = [float(win['start']), *(float(r['short']) for r in runs), float(win['extended'])]
        for policy, j in choose(values).items():
            tag = STAGES[j]
            decisions[power, policy] = tag, int(win['trial']) if j else -1, float(win[tag])
    result = {}
    for r in tests:
        power, policy = float(r['p']), r['policy']
        key = power, policy
        check(r.keys() == meta | {'policy', 'stage', 'validation', *KEYS} and key in decisions
              and key not in scored and prior_audit.valid(r, KEYS), 'Invalid test row')
        stage, j, cost = decisions[key]
        check(stage == r['stage'] and j == int(r['trial']) and cost == float(r['validation']),
              'Test choice disagrees with validation')
        model = (power if stage != 'start' else None, stage)
        metrics = tuple(float(r[k]) for k in KEYS)
        check(shared.setdefault(model, metrics) == metrics, 'Repeated scores changed')
        scored[key] = r
    check(len(scored) == len(decisions), 'Missing score')
    for p in POWERS:
        ref = old_choices[200, 'independent', p]
        result[p] = dict(v13=ref, original_start={k: ref['start_'+k] for k in KEYS},
                         ratio=ratios[p], **{label: scored[p, label] for label in POLICIES})
    return result


def summarize(name, n, blocks):
    for p, metric in product(POWERS, KEYS):
        def values(key, power=p):
            return np.array([float(row[power][key][metric]) for row in blocks])

        a = values('selected')
        other = values('selected', 1.5-p)
        common = dict(dataset=name, ntrain=n, p=p, metric=metric, n=len(blocks))
        for mode in ('original_start', 'v13', *POLICIES):
            common[mode] = values(mode).mean()
        diff = a-values('v13')
        common.update(delta=diff.mean(), paired_sd=diff.std(ddof=1), wins=int(sum(diff < 0)),
                      vs_start=int(sum(a < values('start'))), vs_other=int(sum(a < other)),
                      tied_other=int(sum(a == other)))
        for tag in STAGES:
            common['n_'+tag] = sum(row[p]['selected']['stage'] == tag for row in blocks)
        ratio = np.array([row[p]['ratio'] for row in blocks])
        yield dict(**common, mean_objective_ratio=ratio.mean(), reduced=int(sum(ratio < 1)))


def records(folder, name):
    keys = set(product([name], SIZES, SEEDS))
    tables = {}
    for k in ('trials', 'tests', 'reference', 'baseline', 'timing'):
        rows = group(read(folder/(name+'_'+k+'.csv')))
        check(set(rows) == keys, 'Wrong split coverage')
        tables[k] = rows
    return {idx: {k: v[idx] for k, v in tables.items()} for idx in keys}


def audit(folder):
    rows, times = [], []
    for name in NAMES:
        logs = records(folder, name)
        for n in SIZES:
            batch = [logs[name, n, s] for s in SEEDS]
            blocks = [verify(name, n, **r) for r in batch]
            rows.extend(summarize(name, n, blocks))
            old_ns, new_ns = [np.array([int(r['timing'][0][k+'_ns']) for r in batch])
                              for k in ('v13', 'v14')]
            times.append(dict(dataset=name, ntrain=n, n=len(batch),
                              v13_s=np.median(old_ns)/1e9, v14_s=np.median(new_ns)/1e9,
                              ratio=np.median(new_ns)/np.median(old_ns), wins=sum(new_ns < old_ns)))
    for filename, table in [('summary.csv', rows), ('speed.csv', times)]:
        path = folder/filename
        if path.exists():
            check(read(path) == [{k: str(v) for k, v in r.items()} for r in table], 'Summary mismatch')
        else:
            save(path, table)
    print(f'Checked {len(rows)} score summaries and {len(times)} timing summaries.')


def replay(folder, cache):
    for name in NAMES:
        logs = records(folder, name)
        x, y = data(name, cache)
        for n in SIZES:
            key = name, n, SEEDS[0]
            repeat = run(x, y, *key)
            for k, rows in repeat.items():
                if k != 'timing':
                    check([{j: str(v) for j, v in r.items()} for r in rows] == logs[key][k],
                          f'Nonidentical replay for {key}, {k}')
            print(name, n, 'replayed', flush=True)


def small():
    rng = np.random.default_rng(1031)
    x, y = rng.normal(size=(432, 16)), rng.normal(size=(432, 2))
    seed, n = 38, 32
    altered = y.copy()
    altered[np.random.default_rng(seed).permutation(len(y))[:200]] += 100.
    check(choose([1.]*4)['selected'] == 0, 'Tie policy')
    for name in NAMES:
        log = run(x, y, name, n, seed)
        verify(name, n, **log)
        changed = run(x, altered, name, n, seed)
        check(changed['trials'] == log['trials'] and all(
            a['stage'] == b['stage'] and a['trial'] == b['trial'] and a['rmse']+90 < b['rmse']
            for a, b in zip(log['tests'], changed['tests'], strict=True)), 'Test isolation')
        original, _ = old.run(x, y, name, n, seed)
        check(original == log['reference'], 'v13 parity')
        for key, edit in [('trials', dict(history='1 2')), ('trials', dict(fusion=0)),
                          ('trials', dict(assignment='3.0 3.0')), ('tests', dict(validation=-1)),
                          ('tests', dict(stage='short')), ('tests', dict(rmse=np.nan))]:
            bad = dict(log)
            bad[key] = [dict(log[key][0], **edit), *log[key][1:]]
            with np.testing.assert_raises(ValueError):
                verify(name, n, **bad)
        bad = dict(log)
        bad['trials'] = [dict(r, continuation='0') if r['continuation'] else r
                         for r in log['trials']]
        with np.testing.assert_raises(ValueError):
            verify(name, n, **bad)
    print('v13 parity, ties, test isolation and log rejection passed.')


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--run', choices=NAMES)
    action.add_argument('--audit', action='store_true')
    action.add_argument('--replay', action='store_true')
    action.add_argument('--check', action='store_true')
    parser.add_argument('--cache', default='.cache')
    parser.add_argument('--out', type=Path, default=Path('results/power/v14'))
    args = parser.parse_args()
    if args.run:
        experiment(args.run, args.cache, args.out)
    elif args.audit:
        audit(args.out)
    elif args.replay:
        replay(args.out, args.cache)
    else:
        small()
