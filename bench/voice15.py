"""Support-constrained center corrections for Parkinsons MMTPL. See voice15.md."""
from argparse import ArgumentParser
from functools import partial
from pathlib import Path

import numpy as np

import voice11
import voice12
import voice14
import voice_days
from balance_check import balance
from fast_models import combine, dot, objective, parameters, queries
from residual_step import grid, train
from tune import save
from voice13 import smallest
from voice14 import NAME, SHORT, VERSIONS, load, partition, voice9, voice_prior

BATCHES = {'row': (1510270, 20), 'day': (1520270, 20)}
ARMS = ('global', 'dense', 'dense_local', 'v14', 'v14_local', 'unshrunk', 'local', 'full')


def project(g, cfg, part, a, b, bound, *, shrink):
    """Prune once. Restore training-center values on the retained support."""
    if (g.method != 'MMTPL' or g.d != 17 or part not in ('local', 'full')
            or (part == 'local' and b[:g.T].any()) or not np.all(g.x[:, -1] == 1.)
            or not np.isfinite(bound) or bound < 0):
        raise ValueError('Invalid model, restriction or objective')
    target = combine(g, b)
    u = a.copy()
    # Retain the same subject masks as v14.
    energy = g.R.T @ ((g.x[:, :-1]*a[g.task, :-1]*target[:, :-1])**2)
    drop = np.argsort(energy, axis=1, kind='stable')[:, :2]
    u[np.arange(g.T)[:, None], drop] = 0.
    center = np.stack([np.median(t, axis=0) for t in np.split(target, g.start[1:])])
    center[:, -1] = 0.
    shared, personal = (.75, .5) if shrink else (1., 1.)
    z = np.zeros_like(b)
    if part == 'full':
        z[:g.T] = shared*center
        z[:g.T][u == 0.] = 0.
    # Give both arms the same effective starting rule before masking.
    rows = z[g.T:]
    rows[:] = personal*target+(shared-personal)*center[g.task]-z[g.task]
    design = g.x*u[g.task]
    slots = 2*g.n-(u.size if part == 'full' else 0)
    if slots < 0:
        raise ValueError('Insufficient budget for task rows')
    score = np.abs(rows[:, :-1])*np.hypot(u[g.task, :-1], design[:, :-1])
    mask = smallest(score, score.size-slots)
    rows[:, :-1][mask] = 0.
    residual = dot(g.x*a[g.task], target)-dot(design, combine(g, z))
    design[:, :-1][mask] = 0.
    rows += design*(residual/(dot(design, design)+1e-4))[:, None]
    (u, z), _ = balance(g, cfg, (u, z), part)
    loss = objective(g, u, z, cfg)[0]
    if np.isfinite(loss) and 0 <= loss <= bound:
        return u, z, loss, True
    return a, b, bound, False


def models(study, p, cache, version, *, shrink, full_only=False):
    """One pilot per profile, independent fits of the two representations."""
    g = study.g
    if (study.name != NAME or version not in VERSIONS
            or cache.setdefault('source15', (g, version)) != (g, version)):
        raise ValueError('Use one cache per fold and coordinate system')
    state, start = {}, {}
    base = train(study, p, cache, capture=state, parts=() if full_only else ('global',))
    voice11.update(g, p, state, cache, version, state['proposal'][1][g.T:], (), capture=start)
    out = {} if full_only else {'global': (base['global'][0], {})}
    for part in (('full',) if full_only else ('local', 'full')):
        pair = {}
        theta, log = voice12.refine(g, p, state, start, cache, part, capture=pair)[part]
        args = (g, state['cfg'], part, pair['factors'], pair['loadings'], log['final'])

        def record(result):
            u, z, loss, ok = result
            if part == 'local' and z[:g.T].any():
                raise ArithmeticError('Invalid local restriction')
            pred = parameters(g, u, z)
            kept = np.count_nonzero(z[g.T:, :-1])
            slots = kept+g.n+(u.size if part == 'full' else 0)
            zeros = 16*g.n-np.count_nonzero(pred[:, :-1])
            if not np.isfinite(pred).all() or (ok and (slots > 3*g.n or zeros < 2*g.n)):
                raise ArithmeticError('Invalid sparse representation')
            return pred, dict(bound=log['final'], loss=loss, accepted=int(ok),
                              slots=slots, effective_zeros=zeros, local_nnz=kept)

        out[part] = record(project(*args, shrink=shrink))
        if not full_only:
            suffix = '_local' if part == 'local' else ''
            out['dense'+suffix] = theta, {}
            out['v14'+suffix] = record(voice14.compress(*args))
            if part == 'full':
                out['unshrunk'] = record(project(*args, shrink=False)) if shrink else out[part]
    return out


def run(data, seed, version, days=None, *, development=False):
    """Use the v14 shortlist with no access to test scores during selection."""
    x, y = (partition(*data, NAME, 'MMTPL', seed) if days is None
            else voice_days.grouped(data, seed, days))
    mod = voice9 if version == 'metric' else voice_prior
    study, val = mod.prepare(x[0], y[0], x[1])
    options = list(grid(NAME))
    ids = SHORT[version]
    picked, trace = voice11.search_paired(study, val, y[1], version,
                                          [options[i] for i in ids], ARMS,
                                          partial(models, shrink=days is not None))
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


def main():
    ap = ArgumentParser(description=__doc__)
    ap.add_argument('version', choices=VERSIONS)
    ap.add_argument('batch', choices=BATCHES)
    ap.add_argument('--cache', default='.cache')
    ap.add_argument('--out', type=Path, default=Path('results/voice15'))
    ap.add_argument('--offset', type=int, default=0)
    ap.add_argument('--runs', type=int)
    arg = ap.parse_args()
    first, count = BATCHES[arg.batch]
    runs = count-arg.offset if arg.runs is None else arg.runs
    if runs < 1 or arg.offset < 0 or arg.offset+runs > count:
        ap.error('Invalid seed range')
    arg.out.mkdir(parents=True, exist_ok=True)
    data = voice_prior.transform(load(NAME, arg.cache))
    days = voice_days.load_days(arg.cache) if arg.batch == 'day' else None
    for seed in range(first+arg.offset, first+arg.offset+runs):
        dest = arg.out/f'{arg.version}_{seed}.csv'
        trials = dest.with_name(dest.stem+'_trials.csv')
        if dest.exists() or trials.exists():
            ap.error('Choose a fresh output directory')
        scores, history = run(data, seed, arg.version, days)
        save(trials, history)
        save(dest, scores)
        print(arg.version, arg.batch, seed, flush=True)


if __name__ == '__main__':
    main()
