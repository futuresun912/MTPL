"""Training-only local slopes and equal-budget searches for two-level MMTPL.

Run from the project root. See SLOPES.md for controls and seed groups.
"""
from argparse import ArgumentParser
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
from scipy.linalg import cho_solve
from scipy.spatial.distance import cdist

from balance_check import balance
from controlled import NAMES, provider, sampler
from fast_models import dot, fit, parameters, queries
from paired_levels import Plan
from repeated import load, partition
from tune import save

BASES = (840270, 850270)
CONFIRM = (860270, 870270)
RUNS = 20
ARMS = ('full', 'global', 'local')
SEARCHES = ('fixed', 'tpe')
PENALTIES = ('factor', 'fusion', 'l1')
PREFIX = 8


@dataclass(frozen=True)
class Profile:
    plan: Plan
    slope: float
    fraction: float


def profiles(name):
    """The two searches share 14 initial predictors and the first eight fits."""
    if name == 'Computer':
        priors = ((.5, 2.), (.25, 1.), (.25, 2.), (.5, 1.))
        for i in range(14):
            # Vary the pooled field independently of the student intercept.
            weight = (.75, 1., .5, 1.25)[i//4]
            residual = (.005, .001, .001, .005)[i//4]
            f, gamma, tau = ((.125, 16., .03125), (.25, 8., .0625),
                             (.0625, 16., .015625), (.125, 8., .03125))[i % 4]
            if i//4 == 1:
                f, gamma = .125, 16.
            yield Profile(Plan(*priors[i % 4], residual, f, gamma, tau, 1.),
                          weight, 1/16 if residual == .005 else 1/64)
    elif name == 'Parkinsons':
        for i, ridge in enumerate((64., 128., 32., 192., 48., 96., 256.)):
            for j, pooled in enumerate((.375, .625)):
                residual = (.5, .625, .375, .5)[(i+2*j) % 4]
                f, gamma, tau, rate = ((128., 8., 1., .125), (64., 8., .5, .125),
                                       (128., 4., 1., .25), (128., 8., .5, .25))[(i+j) % 4]
                yield Profile(Plan(ridge, pooled, residual, f, gamma, tau, rate),
                              (.5, .25)[j], 1.)
    else:
        raise ValueError('Expected Computer or Parkinsons')


def ratings_field(g, residual):
    """Fit the nonlinear part of the training design means by local ridge.

    Every distinct training design contributes one residual mean. Exclude
    the anchor itself. The linear part already has a task coefficient.
    """
    z, index, counts = np.unique(g.x, axis=0, return_inverse=True, return_counts=True)
    if len(z) <= 1:
        return np.zeros_like(g.x)
    index = index.ravel()
    means = np.bincount(index, weights=residual)/counts
    error = means-z@np.linalg.lstsq(z, means, rcond=None)[0]
    d2 = cdist(z, z, 'sqeuclidean')
    np.fill_diagonal(d2, np.inf)
    k = min(8, len(z)-1)
    weights = (d2 <= np.partition(d2, k-1, axis=1)[:, k-1, None]).astype(float)
    weights /= weights.sum(axis=1, keepdims=True)
    gram = z.T @ (z[None, :, :]*weights[:, :, None])
    rhs = (weights*error)@z
    coef = np.linalg.solve(gram+.1*np.eye(g.d), rhs[..., None])[..., 0]
    return coef[index]


def voice_field(study, w):
    """Analytic gradient of the training Gaussian residual smoother."""
    fields = []
    for x, y, slope, chol in zip(study.g.xs, study.g.ys, w, study.systems, strict=True):
        width = x.shape[1]-1
        alpha = cho_solve(chol, y-x@slope)
        kernel = np.exp(-cdist(x, x, 'sqeuclidean')/(2*width))
        fields.append((kernel@(x*alpha[:, None])-x*(kernel@alpha)[:, None])/width)
    return np.vstack(fields)


def initial(study, profile, cache):
    """Return ordinary MMTPL factors. No query rows enter the local slopes."""
    g, plan = study.g, profile.plan
    a, b = study.initialize(plan)
    if not profile.slope:
        return a, b
    key = plan.strength, plan.noise
    rating = study.name == 'Computer'
    if key not in cache:
        w, residual = study.cache[key]
        cache[key] = ratings_field(g, residual) if rating else voice_field(study, w)
    h = a[g.task]
    shift = profile.slope*cache[key]*h/(h*h+(.001 if rating else .005))
    if not rating:
        shift *= plan.residual
        # Match each fitted kernel value at its anchor, changing only the tangent.
        shift[:, -1] = -dot(g.x[:, :-1], shift[:, :-1]*h[:, :-1])/h[:, -1]
    b[g.T:] += shift
    return a, b


def solve(study, profile, pair, part):
    """Scale after imposing a restriction and accept only objective descent."""
    g, plan = study.g, profile.plan
    if part == 'start':
        return parameters(g, *pair), dict(initial='', final='', steps='', local_rms='')
    a, b = (v.copy() for v in pair)
    if study.name == 'Computer':
        a[:, -1] /= 32.
        b[:, -1] *= 32.
    cfg = plan.params()
    restricted, _ = balance(g, cfg, (a, b), part)
    info = {}
    theta, h = fit(g, cfg, part, initial_pair=restricted, rate=plan.rate,
                   local_fraction=profile.fraction, diagnostics=info, keep_factors=True)
    if not np.isfinite(h).all() or np.any(np.diff(h) > 0):
        raise ArithmeticError('Invalid objective history')
    a, b = info['pair']
    if (part == 'global' and b[g.T:].any()) or (part == 'local' and b[:g.T].any()):
        raise ArithmeticError('Invalid level restriction')
    local = b[g.T:]*a[g.task]
    return theta, dict(initial=h[0], final=h[-1], steps=len(h)-1,
                       local_rms=np.sqrt(np.sum(local*local)/g.n))


def propose(search, profile, i, name):
    """Tune absolute penalties with independent validation histories."""
    p = profile.plan
    center = (.125, 16., .03125) if name == 'Computer' else (128., 8., 1.)
    if i < PREFIX:
        search.enqueue_trial({k: getattr(p, k) for k in PENALTIES})
    trial = search.ask()
    values = {k: trial.suggest_float(k, c/4, 4*c, log=True)
              for k, c in zip(PENALTIES, center, strict=True)}
    return trial, replace(profile, plan=replace(p, **values))


def fields(profile):
    return dict(**asdict(profile.plan), slope=profile.slope, fraction=profile.fraction)


def distinct_profiles():
    """Replace duplicate global settings by a logarithmic fusion path."""
    seen = set()
    for base in profiles('Computer'):
        plan = base.plan
        key = (plan.strength, plan.noise, plan.factor, plan.l1, plan.rate)
        # Each repeat keeps the same task prior and varies only fusion.
        for scale in (1., .5, 2., .25, 4.):
            gamma = plan.fusion*scale
            if (key, gamma) not in seen:
                seen.add((key, gamma))
                yield replace(base, plan=replace(plan, fusion=gamma), slope=0.)
                break
        else:
            raise ValueError('Insufficient distinct global penalties')


def select(study, q, target, seed, step_study=False, distinct=False):
    """Freeze the winners of all searches before accepting any test rows."""
    picked, trace, cache = {}, [], {}

    def record(label, i, setting, pair, part, reuse=None):
        if reuse is None:
            theta, info = solve(study, setting, pair, part)
            val = study.score(theta, q, target)['rmse']
            reuse = theta, info, val
        theta, info, val = reuse
        row = dict(label=label, trial=i, validation=val, **fields(setting), **info)
        trace.append(row)
        if label not in picked or val < picked[label][0]['validation']:
            picked[label] = row, theta
        return reuse

    if distinct:
        if study.name != 'Computer' or step_study:
            raise ValueError('Distinct global control is a separate Computer study')
        for i, base in enumerate(distinct_profiles()):
            record('distinct_global', i, base, initial(study, base, cache), 'global')
        return picked, trace

    engines = {part: sampler(seed) for part in ARMS}
    for i, base in enumerate(profiles(study.name)):
        offsets = replace(base, slope=0.)
        raw = initial(study, offsets, cache)
        pair = initial(study, base, cache)
        record('start', i, base, pair, 'start')
        record('offset_only', i, offsets, raw, 'full')
        for part in ARMS:
            fixed = record('fixed_'+part, i, base, pair, part)
            if step_study:
                smaller = replace(base, fraction=base.fraction/4)
                record('quarter_'+part, i, smaller, pair, part,
                       fixed if part == 'global' else None)
            trial, candidate = propose(engines[part], base, i, study.name)
            fit_result = record('tpe_'+part, i, candidate, pair, part,
                                fixed if base == candidate else None)
            engines[part].tell(trial, fit_result[2])
    return picked, trace


def run(raw, name, seed, validation_only=False, step_study=False, distinct=False):
    mod = provider(name)
    data = mod.transform(raw) if name == 'Parkinsons' else raw
    x, y = partition(*data, name, 'MMTPL', seed)
    study, val = mod.prepare(x[0], y[0], x[1])
    winners, trace = select(study, queries(study.g, val), y[1], seed, step_study, distinct)
    meta = dict(dataset=name, seed=seed, n_train=study.g.n, n_val=sum(map(len, y[1])))
    history = [dict(**meta, **r) for r in trace]
    if validation_only:
        return [], history
    test = x[2]
    if name == 'Parkinsons':
        train, test = mod.acoustic_coordinates(x[0], test)
        np.testing.assert_array_equal(study.g.x, np.vstack(train))
    q = queries(study.g, test)
    scores = [dict(**meta, **r, n_test=sum(map(len, y[2])), **study.score(theta, q, y[2]))
              for r, theta in winners.values()]
    return scores, history


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument('dataset', choices=NAMES)
    p.add_argument('--seeds', type=int, nargs='+')
    mode = p.add_mutually_exclusive_group()
    mode.add_argument('--distinct', action='store_true', help='Check 14 different global settings')
    mode.add_argument('--step-study', action='store_true', help='Also test a quarter local step')
    p.add_argument('--repeats', type=int, default=RUNS)
    p.add_argument('--validation-only', action='store_true')
    p.add_argument('--cache', default='.cache')
    p.add_argument('--out', type=Path, default=Path('results/slopes'))
    args = p.parse_args()
    if args.distinct and args.dataset != 'Computer':
        p.error('Only Computer needs the distinct global check')
    if args.distinct:
        args.out = args.out/'distinct'
    default = BASES+CONFIRM if args.distinct else (CONFIRM if args.step_study else BASES)
    bases = args.seeds or default
    indices = [b+i for b in bases for i in range(args.repeats)]
    if not indices or min(indices) < 0 or max(indices) >= 2**32 or len(indices) != len(set(indices)):
        p.error('Use positive repeats and unique valid seeds')
    args.out.mkdir(parents=True, exist_ok=True)
    raw = load(args.dataset, args.cache)
    for base in bases:
        stem = f'{args.dataset}_{base}'+('_dev' if args.validation_only else '')
        dest, log = [args.out/(stem+s) for s in ('.csv', '_trials.csv')]
        if dest.exists() or log.exists():
            p.error('Use a fresh output directory')
        results, trials = [], []
        for seed in range(base, base+args.repeats):
            rows, history = run(raw, args.dataset, seed, args.validation_only,
                                args.step_study, args.distinct)
            results.extend(rows)
            trials.extend(history)
            save(log, trials)
            save(dest, results)
            print(args.dataset, seed, flush=True)


if __name__ == '__main__':
    main()
