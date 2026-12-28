"""Matched two-level MMTPL fits, with independent and fixed-profile controls."""
from argparse import ArgumentParser
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from balance_check import balance
from controlled import BATCHES, candidates, provider
from fast_models import fit, parameters, queries
from paired_levels import Plan
from repeated import load, partition
from tune import save

NAMES = ('Computer', 'Parkinsons', 'WQ')
NEW = (620270, 630270)
PARTS = ('full', 'local', 'global', 'start', 'linear')
BORROW = {'start_at_full': ('start', 'full'), 'full_at_start': ('full', 'start'),
          'local_at_full': ('local', 'full'), 'global_at_full': ('global', 'full'),
          'full_at_local': ('full', 'local'), 'full_at_global': ('full', 'global')}


def batches(name):
    return (BATCHES[:4] if name == 'WQ' else BATCHES) + NEW


def grid(name):
    """Yield start, factorization rule and local update fraction in fixed order."""
    if name == 'WQ':
        priors = [(512., .4), (128., .7), (512., 0.), (64., .4),
                  (128., 1.), (256., .7), (64., .85)]
        for i, (ridge, blend) in enumerate(priors):
            for clip in (3., 6.):
                # Include a conservative step and a stronger shrinkage step.
                params = ((16., 1., .25, .25) if i < 4 else (64., 4., 1., .5))
                if clip == 6.:
                    params = (1., .25, .0625, .125)
                yield Plan(ridge, blend, clip, *params), 'column', 1.
        return
    for p in candidates(name, 'MMTPL'):
        if name == 'Computer' and p.residual <= .025:
            small = p.residual == .01
            plan = replace(p, factor=.125 if small else 2., fusion=16. if small else 4.,
                           l1=.03125, rate=.85)
            yield plan, 'intercept', 1/16 if small else 1.
        elif name == 'Parkinsons' and p.strength <= 96.:
            yield replace(p, factor=128., fusion=8., l1=1., rate=.5), 'column', 1.
        else:
            yield p, 'scalar', 1.


def column_balance(g, cfg, pair, part):
    """Exact p=1 column minimum for the common-slope beta initialization.

    Every nonzero edge difference is confined to the last coordinate.
    Positive column scales therefore separate, even with graph fusion.
    If either cost vanishes there may be no finite positive minimizer.
    Such columns retain their original scale.
    """
    a, b = pair
    if (g.method != 'MMTPL' or g.p != 1 or part not in ('full', 'global', 'local')
            or a.shape != (g.T, g.d) or b.shape != (g.T+g.n, g.d)
            or not np.all(np.isfinite(a)) or not np.all(np.isfinite(b))
            or not all(np.isfinite(x) and x >= 0 for x in (cfg.factor, cfg.fusion, cfg.l1))
            or not np.all(b[:g.T, :-1] == b[0, :-1]) or np.any(b[g.T:, :-1])):
        raise ValueError('Expected a shared beta start with only local intercepts')
    b = b.copy()
    if part == 'local':
        b[g.T:] += b[g.task]
        b[:g.T] = 0.
    elif part == 'global':
        b[g.T:] = 0.
    u = cfg.factor*np.linalg.norm(a, axis=0)
    v = cfg.l1*np.abs(b).sum(0)
    v[-1] += cfg.fusion*g.fusion_norm(g.dist(b))
    c = np.sqrt(np.divide(v, u, out=np.ones_like(u), where=(u > 0) & (v > 0)))
    if not np.isfinite(c).all() or np.any(c <= 0):
        raise FloatingPointError('Invalid column scale')
    return a*c, b/c


def prepare_pair(g, cfg, pair, part, rule):
    if rule == 'column':
        return column_balance(g, cfg, pair, part)
    if rule == 'intercept':
        a, b = (v.copy() for v in pair)
        a[:, -1] /= 16.
        b[:, -1] *= 16.
        pair = a, b
    elif rule != 'scalar':
        raise ValueError('Invalid scale rule')
    return balance(g, cfg, pair, part)[0]


def train(study, setting, part):
    plan, rule, fraction = setting
    g = study.g
    pair = study.initialize(plan)
    if part in ('start', 'linear'):
        a, b = pair
        if part == 'linear':
            b = b.copy()
            b[g.T:] = 0.
        return parameters(g, a, b), None, dict(initial='', final='', steps='', local_rms='')
    cfg = plan.params()
    if part in ('undamped', 'undamped_local'):
        part = 'full' if part == 'undamped' else 'local'
        fraction = 1.
    pair = prepare_pair(g, cfg, pair, part, rule)
    info = {}
    theta, h = fit(g, cfg, part, initial_pair=pair, rate=plan.rate,
                   local_fraction=fraction, diagnostics=info, keep_factors=True)
    if not np.all(np.isfinite(h)) or np.any(np.diff(h) > 0):
        raise ArithmeticError('Invalid accepted objective curve')
    a, b = info['pair']
    shared = a*b[:g.T]
    local = theta-shared[g.task]
    if (part == 'local' and np.any(shared)) or (part == 'global' and np.any(local)):
        raise ValueError('Restriction failed')
    diag = dict(initial=h[0], final=h[-1], steps=len(h)-1,
                local_rms=np.sqrt(np.sum(local*local)/g.n))
    return theta, shared, diag


def parts(name):
    return PARTS + (('undamped', 'undamped_local') if name == 'Computer' else ())


def loss(name, metrics, scale):
    if name == 'WQ':
        return metrics['rmse']+.7*metrics['mae']+.25*scale*metrics['nmse']
    return metrics['rmse']


def select(study, q, val, name):
    """Keep only the winners and the candidates needed for crossed diagnostics."""
    best, picked, trace, bank = {}, {}, [], {}
    scale = getattr(study, 'scale', 0.)
    for i, setting in enumerate(grid(name)):
        plan, rule, fraction = setting
        cache = {}
        for part in parts(name):
            key = part
            if fraction == 1. and part in ('undamped', 'undamped_local'):
                key = 'full' if part == 'undamped' else 'local'
            if key not in cache:
                theta, shared, info = train(study, setting, part)
                values = study.score(theta, q, val)
                cache[key] = theta, shared, info, values
            theta, shared, info, values = cache[key]
            score = float(loss(name, values, scale))
            if not np.isfinite(score):
                raise ArithmeticError('Invalid validation loss')
            actual_fraction = 1. if part.startswith('undamped') else fraction
            row = dict(part=part, trial=i, scale_rule=rule, fraction=actual_fraction,
                       **asdict(plan), **info, val_rmse=values['rmse'], val_nmse=values['nmse'],
                       val_mae=values['mae'], train_scale=scale, validation=score)
            trace.append(row)
            record = (row, theta, shared)
            if score < best.get(part, np.inf):
                picked[part], best[part] = record, score
            if part == 'full':
                bank[i] = record
            elif part in ('local', 'global', 'start') and picked['full'][0]['trial'] == i:
                picked[part+'_at_full'] = record
    for source in ('local', 'global', 'start'):
        picked['full_at_'+source] = bank[picked[source][0]['trial']]
    return picked, trace


def evaluate(study, q, target, picked):
    """Score the frozen choices and the components of the winner without refitting."""
    g = study.g
    row, theta, shared = picked['full']
    task = shared[g.task]
    extra = {'frozen_global': (row, task, None), 'frozen_local': (row, theta-task, None)}
    cache, results = {}, []
    for label, (meta, model, _) in {**picked, **extra}.items():
        key = id(model)
        if key not in cache:
            cache[key] = study.score(model, q, target)
        results.append(dict(label=label, n_test=sum(map(len, target)), **meta, **cache[key]))
    return results


def run(raw, name, seed, mapped=False, validation_only=False):
    if mapped and name != 'Computer':
        raise ValueError('Only Computer supports the supervised map')
    if name == 'WQ':
        from water import Water, indicators
        raw = indicators(raw)
    elif name == 'Parkinsons':
        raw = provider(name).transform(raw)
    x, y = partition(*raw, name, 'MMTPL', seed)
    if name == 'WQ':
        study, val = Water(x[0], y[0]), x[1]
    else:
        mod = provider(name)
        train, val = mod.design_coordinates(x[0], y[0], x[1]) if mapped else x[:2]
        study, val = mod.prepare(train, y[0], val)
    picked, trace = select(study, queries(study.g, val), y[1], name)
    fields = dict(dataset=name, seed=seed, mapped=int(mapped), n_train=study.g.n,
                  n_val=sum(map(len, y[1])))
    history = [dict(**fields, **r) for r in trace]
    if validation_only:
        return [], history
    test = x[2]
    if mapped or name == 'Parkinsons':
        if mapped:
            train, test = mod.design_coordinates(x[0], y[0], test)
        else:
            train, test = mod.acoustic_coordinates(x[0], test)
        np.testing.assert_array_equal(study.g.x, np.vstack(train))
    results = evaluate(study, queries(study.g, test), y[2], picked)
    return [dict(**fields, **r) for r in results], history


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('name', choices=NAMES)
    parser.add_argument('--seeds', nargs='+', type=int)
    parser.add_argument('--repeats', type=int, default=10)
    parser.add_argument('--out', type=Path, default=Path('results/joint'))
    parser.add_argument('--cache', default='.cache')
    parser.add_argument('--rating-map', action='store_true')
    parser.add_argument('--validation-only', action='store_true')
    a = parser.parse_args()
    bases = a.seeds or batches(a.name)
    indices = [b+i for b in bases for i in range(a.repeats)]
    if not indices or min(indices)<0 or max(indices)>=2**32 or len(set(indices))!=len(indices):
        parser.error('Expected positive repeats and distinct valid seeds')
    if a.rating_map and a.name != 'Computer':
        parser.error('Use --rating-map with Computer')
    folder = a.out/('mapped' if a.rating_map else 'matched')
    folder.mkdir(exist_ok=True, parents=True)
    data = load(a.name, a.cache)
    for base in bases:
        stem = f'{a.name}_{base}' + ('_dev' if a.validation_only else '')
        dest, log = [folder/(stem+suffix) for suffix in ('.csv', '_trials.csv')]
        if dest.exists() or log.exists():
            parser.error('Select an unused output path')
        rows, trials = [], []
        for seed in range(base, base+a.repeats):
            r, t = run(data, a.name, seed, a.rating_map, a.validation_only)
            rows.extend(r)
            trials.extend(t)
            save(log, trials)
            save(dest, rows)
            print(folder.name, a.name, seed, flush=True)


if __name__ == '__main__':
    main()
