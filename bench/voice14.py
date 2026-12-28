"""MMTPL task centering with a fixed loading budget. See voice14.md."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

import voice11
import voice12
import voice13
from balance_check import balance
from fast_models import combine, dot, objective, parameters, queries
from repeated import load, partition
from residual_step import grid, train
from tune import save
from voice_days import grouped, load_days
from voice13 import NAME, STRESS, VERSIONS, voice9, voice_prior

# Top four by mean v13 validation RMSE, then original order for ties.
SHORT = {'residual': (2, 6, 10, 13), 'metric': (0, 6, 8, 12)}
ARMS = ('global', 'dense', 'dense_local', 'v13', 'uncentered', 'local', 'full')
BATCHES = {'row': (1420270, 60), 'day': (1430270, 20), 'stress': (STRESS, 1)}


def compress(g, cfg, part, a, b, bound, *, center=True):
    """Try a 3N budget (including intercepts), keeping a dense escape route."""
    if (g.method != 'MMTPL' or g.d != 17 or part not in ('local', 'full')
            or (part == 'local' and b[:g.T].any()) or not np.all(g.x[:, -1] == 1.)
            or not np.isfinite(bound) or bound < 0):
        raise ValueError('Invalid voice model, local restriction or bound')
    task = g.task
    slopes = combine(g, b)[:, :-1]
    effective = slopes*a[task, :-1]
    x = g.x[:, :-1]
    # Remove the two least active transformed coordinates in each task.
    energy = g.R.T @ ((x*effective)**2)
    if not np.isfinite(energy).all():
        raise ValueError('Nonfinite slope energy')
    u = a.copy()
    drop = np.argsort(energy, axis=1, kind='stable')[:, :2]
    u[np.arange(g.T)[:, None], drop] = 0.
    z = b.copy()
    if part == 'full' and center:
        # At fixed effective loadings, a task shift leaves its local edges
        # unchanged. Its median minimizes the local L1 term alone.
        blocks = np.split(slopes, g.start[1:])
        z[:g.T, :-1] = np.stack([np.median(block, axis=0) for block in blocks])
    z[:g.T, :-1][u[:, :-1] == 0.] = 0.
    local = z[g.T:, :-1]
    local[:] = slopes-z[task, :-1]
    factors = u[task]
    reserve = g.T*g.d if part == 'full' else 0
    cap = 2*g.n-reserve
    if cap < 0:
        return a, b, bound, False
    score = np.abs(local)*np.sqrt(np.abs(factors[:, :-1]))
    local[voice13.smallest(score, local.size-cap)] = 0.
    # Compensate the lost training-center contribution before rebalancing.
    missing = dot(x, effective-(local+z[task, :-1])*factors[:, :-1])
    h = factors[:, -1]
    z[g.T:, -1] += missing*h/(h*h+1e-4)
    (u, z), _ = balance(g, cfg, (u, z), part)
    loss = objective(g, u, z, cfg)[0]
    if np.isfinite(loss) and 0 <= loss <= bound:
        return u, z, loss, True
    return a, b, bound, False


def models(study, p, cache, version, *, full_only=False, capture=None):
    """Share training work across controls, or produce just the joint fit."""
    g = study.g
    if (study.name != NAME or version not in VERSIONS or g.d != 17 or
            cache.setdefault('source14', (g, version)) != (g, version)):
        raise ValueError('Use one cache per training set and coordinate system')
    state, start = {}, {}
    base = train(study, p, cache, capture=state, parts=() if full_only else ('global',))
    voice11.update(g, p, state, cache, version, state['proposal'][1][g.T:], (), capture=start)
    out = {} if full_only else {'global': (base['global'][0], {})}
    for part in (('full',) if full_only else ('local', 'full')):
        pair = {}
        theta, log = voice12.refine(g, p, state, start, cache, part, capture=pair)[part]
        a, b = pair['factors'], pair['loadings']
        cfg, bound = state['cfg'], log['final']
        if not full_only:
            out['dense' if part == 'full' else 'dense_local'] = theta, {}
            if part == 'full':
                old = voice13.compress(g, a, b, cfg, part, bound)
                out['v13'] = parameters(g, *old[:2]), {}
        labels = ('full', 'uncentered') if part == 'full' and not full_only else (part,)
        for label in labels:
            u, z, loss, ok = compress(g, cfg, part, a, b, bound, center=label != 'uncentered')
            pred = parameters(g, u, z)
            kept = np.count_nonzero(z[g.T:, :-1])
            slots = kept+g.n+(u.size if part == 'full' else 0)
            zeros = g.n*16-np.count_nonzero(pred[:, :-1])
            if (ok and (slots > 3*g.n or zeros < g.n*2)) or not np.isfinite(pred).all():
                raise ArithmeticError('Invalid sparse representation')
            if capture is not None:
                capture[label] = u, z
            out[label] = pred, dict(bound=bound, loss=loss, accepted=int(ok),
                                    slots=slots, effective_zeros=zeros, local_nnz=kept)
    return out


def run(data, seed, version, days=None, *, development=False, exhaustive=False):
    x, y = (partition(*data, NAME, 'MMTPL', seed) if days is None
            else grouped(data, seed, days))
    mod = voice9 if version == 'metric' else voice_prior
    study, val = mod.prepare(x[0], y[0], x[1])
    options = list(grid(NAME))
    ids = list(range(len(options))) if exhaustive else SHORT[version]
    picked, trace = voice11.search_paired(study, val, y[1], version,
                                          [options[i] for i in ids], ARMS, models)
    meta = dict(version=version, seed=seed, n_train=study.g.n, n_val=sum(map(len, y[1])))
    def record(r):
        return dict(meta, **r, profile=ids[r['trial']])
    history = list(map(record, trace))
    if development:
        return [], history
    extra = (y[0],) if version == 'metric' else ()
    train_x, test = mod.acoustic_coordinates(x[0], x[2], *extra)
    np.testing.assert_array_equal(study.g.x, np.vstack(train_x))
    query = queries(study.g, test)
    scores, seen = [], {}
    for policy, chosen in picked.items():
        for arm, (row, theta) in chosen.items():
            key = arm, row['trial']
            if key not in seen:
                seen[key] = study.score(theta, query, y[2])
            scores.append(dict(record(row), policy=policy, n_test=sum(map(len, y[2])),
                               **seen[key]))
    return scores, history


if __name__ == '__main__':
    ap = ArgumentParser(description=__doc__)
    ap.add_argument('version', choices=VERSIONS)
    ap.add_argument('batch', choices=BATCHES)
    ap.add_argument('--cache', default='.cache')
    ap.add_argument('--out', type=Path, default=Path('results/voice14'))
    ap.add_argument('--offset', type=int, default=0)
    ap.add_argument('--runs', type=int)
    ap.add_argument('--exhaustive', action='store_true')
    arg = ap.parse_args()
    base, n = BATCHES[arg.batch]
    runs = n-arg.offset if arg.runs is None else arg.runs
    if runs < 1 or arg.offset < 0 or arg.offset+runs > n:
        ap.error('Invalid seed range')
    arg.out.mkdir(parents=True, exist_ok=True)
    data = voice_prior.transform(load(NAME, arg.cache))
    days = load_days(arg.cache) if arg.batch == 'day' else None
    for seed in range(base+arg.offset, base+arg.offset+runs):
        dest = arg.out/f'{arg.version}_{seed}.csv'
        trials = dest.with_name(dest.stem+'_trials.csv')
        if dest.exists() or trials.exists():
            ap.error('Choose a fresh output directory')
        scores, history = run(data, seed, arg.version, days, exhaustive=arg.exhaustive)
        save(trials, history)
        save(dest, scores)
        print(arg.version, arg.batch, seed, flush=True)
