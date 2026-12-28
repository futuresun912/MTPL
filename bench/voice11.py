"""Paired MMTPL voice fits on two fixed feature pipelines. See voice11.md."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.spatial.distance import cdist

import voice9
import voice_prior
from fast_models import combine, dot, fit, objective, parameters, queries
from repeated import load, partition
from residual_step import accept, fold, grid, intercept, train
from slope_search import fields
from transfer_step import joint_correction, transport, voice
from tune import save

NAME = 'Parkinsons'
BASES = (1180270, 1190270, 1200270)
RUNS = 20
VERSIONS = ('residual', 'metric')
ARMS = ('v10', 'v10_local', 'global', 'proposal', 'local', 'full')


def systems(g, version):
    """Fit a residual metric once per training fold, leaving the graph intact."""
    if version not in VERSIONS:
        raise ValueError('Unknown voice coordinates')
    transform = voice9.repeat_map(g.xs, g.ys, regularization=.05,
                                  power=3 if version == 'residual' else 1)
    metric = transform@transform.T
    out = []
    for x in g.xs:
        z = x[:, :-1]@transform
        k = np.exp(-cdist(z, z, 'sqeuclidean')/16.)
        chol = cho_factor(k+.5*np.eye(len(x)))
        diag = cho_solve(chol, np.eye(len(x))).diagonal().copy()
        out.append((x[:, :-1]@metric, k, chol, diag))
    return out


def direction(g, a, residual, base, systems):
    """Differentiate the smoother in the original graph coordinates."""
    blocks = []
    for u, r, (xm, k, chol, diag) in zip(a, np.split(residual, g.start[1:]), systems, strict=True):
        dual = cho_solve(chol, r)
        fitted = k@dual
        deleted = r-dual/diag
        gain = .5*(base+np.clip(deleted@r/(deleted@deleted+1e-6), 0., 1.))
        grad = (k@(xm*dual[:, None])-xm*fitted[:, None])/8.
        h = u[:-1]
        slope = grad*h/(h*h+.005)
        x = g.xs[len(blocks)][:, :-1]
        bias = fitted-dot(x, slope*h)
        if abs(u[-1]) > 1e-10:
            bias /= u[-1]
        else:
            bias.fill(0.)
        blocks.append(gain*np.column_stack((slope, bias)))
    return np.vstack(blocks)


def consensus(g, b):
    """Minimize L1 at fixed effective loadings with one common task row."""
    out = fold(g, b)
    center = np.median(out, axis=0)
    out[:g.T] = center
    out[g.T:] -= center
    return out


def adjust(g, u, v, slope, part):
    """Apply the same correction to effective loadings in both representations."""
    correction = np.zeros_like(v)
    correction[:g.T] = slope*u/(u*u+.005)
    correction[:g.T, -1] += .25*intercept(g, u, parameters(g, u, v))
    if part == 'local':
        correction = fold(g, correction)
    w = v+correction
    # Regress the current residual on centered within-task predictions.
    total = combine(g, w)
    mean = (g.R.T@total)/np.bincount(g.task)[:, None]
    variation = total-mean[g.task]
    y0 = dot(g.x, u[g.task]*total)
    dy = dot(g.x, u[g.task]*variation)
    alpha = (g.R.T@((g.y-y0)*dy))/((g.R.T@(dy*dy))+.5)
    correction[g.T:] += .75*np.clip(alpha, -.375, .375)[g.task, None]*variation
    if part == 'local':
        correction[g.T:] -= mean[g.task]/16.
    elif part == 'full':
        correction[:g.T] -= mean/16.
    else:
        raise ValueError('Unknown arm')
    return correction


def update(g, p, state, cache, version, local_direction, parts, *, capture=None):
    a, b, cfg = state['a'], state['b'], state['cfg']
    if 'acoustic' not in cache:
        cache['acoustic'] = systems(g, version)
    field = direction(g, a, state['residual'], p.plan.residual, cache['acoustic'])
    delta = np.zeros_like(b)
    delta[g.T:] = .5*(field+local_direction)
    moved, step, first, new = accept(g, cfg, a, b, delta)
    proposal = parameters(g, a, moved)
    slope = transport(g, proposal, cache)
    if capture is not None:
        capture.update(moved=moved, slope=slope, pilot=first, proposal=new, accepted=step)
    models = {'proposal': (proposal, {})}
    for part in parts:
        # Both arms start from the same predictor. The loss can differ.
        if part == 'local':
            start = fold(g, moved)
            before = objective(g, a, start, cfg)[0]
        elif part == 'full':
            start = consensus(g, moved)
            before = objective(g, a, start, cfg)[0]
            if before > new:
                start, before = moved, new
        else:
            raise ValueError('Unknown arm')
        info = {}
        _, h = fit(g, cfg, part, initial_pair=(a, start), rate=.0625, local_fraction=p.fraction,
                   diagnostics=info, keep_factors=True)
        if h[0] != before or not np.isfinite(h).all() or np.any(np.diff(h) > 0):
            raise ArithmeticError('Invalid refinement')
        u, v = info['pair']
        change = adjust(g, u, v, slope, part)
        z, fraction, loss = joint_correction(g, cfg, u, v, change, before)
        if not (0 <= loss <= before) or (part == 'local' and z[:g.T].any()):
            raise ArithmeticError('Invalid loss or restriction')
        # Compare the exact same effective coefficients at fixed task factors.
        same = fold(g, z)
        theta = parameters(g, u, z)
        other = objective(g, u, same, cfg)[0] if part == 'full' else loss
        if not np.array_equal(theta, parameters(g, u, same)):
            raise ArithmeticError('Folding changed prediction coefficients')
        models[part] = theta, dict(pilot_target=first, proposal=new, accepted=step,
            initial=before, steps=len(h)-1, alternating=h[-1], correction_step=fraction,
            final=loss, folded=other, loading_l1=np.abs(z).sum(), folded_l1=np.abs(same).sum(),
            shared=np.linalg.norm(z[:g.T]), individual=np.linalg.norm(z[g.T:]))
    return models


def models(study, p, cache, version, *, full_only=False):
    """Fit the new joint predictor alone or jointly compute all paired controls."""
    if study.name != NAME or study.g.d != 17:
        raise ValueError('Expected 16 voice coordinates plus intercept')
    state = {}
    parts = () if full_only else ('full', 'local', 'global')
    base = train(study, p, cache, capture=state, parts=parts)
    g = study.g
    active = ('full',) if full_only else ('full', 'local')
    out = update(g, p, state, cache, version, state['proposal'][1][g.T:], active)
    if full_only:
        return {'full': out['full']}
    control = voice(g, base, state, cache)
    for label, old in [('v10', 'full'), ('v10_local', 'local_fold'), ('global', 'global')]:
        out[label] = control[old][0], {}
    return out


def search(study, val, truth, version):
    return search_paired(study, val, truth, version, grid(NAME), ARMS, models)


def search_paired(study, val, truth, version, profiles, arms, fit_models):
    """Keep the same first-minimum rule across versions and all controls."""
    q = queries(study.g, val)
    winners, fixed, trials, cache = {}, {}, [], {}
    for i, p in enumerate(profiles):
        group = fit_models(study, p, cache, version)
        current = {}
        for label in arms:
            theta, log = group[label]
            cost = study.score(theta, q, truth)['rmse']
            if not np.isfinite(cost):
                raise ArithmeticError('Nonfinite validation RMSE')
            row = dict(arm=label, trial=i, validation=cost, **fields(p),
                       **{k: log.get(k, '') for k in group['full'][1]})
            trials.append(row)
            current[label] = row, theta
            if label not in winners or cost < winners[label][0]['validation']:
                winners[label] = row, theta
        if winners['full'][0]['trial'] == i:
            fixed = current
    return dict(independent=winners, at_full=fixed), trials


def run(data, seed, version, *, development=False):
    return run_paired(data, seed, version, search, development=development)


def run_paired(data, seed, version, select, *, development=False):
    """Use one split, score on the test partition only after validation."""
    if version not in VERSIONS:
        raise ValueError('Unknown voice coordinates')
    mod = voice9 if version == 'metric' else voice_prior
    x, y = partition(*data, NAME, 'MMTPL', seed)
    study, val = mod.prepare(x[0], y[0], x[1])
    picked, trace = select(study, val, y[1], version)
    meta = dict(version=version, seed=seed, n_train=study.g.n, n_val=sum(map(len, y[1])))
    history = [dict(**meta, **r) for r in trace]
    if development:
        return [], history
    extra = (y[0],) if version == 'metric' else ()
    train_x, test = mod.acoustic_coordinates(x[0], x[2], *extra)
    np.testing.assert_array_equal(study.g.x, np.vstack(train_x))
    q = queries(study.g, test)
    scores, evaluated = [], {}
    for policy, chosen in picked.items():
        for label, (row, theta) in chosen.items():
            key = label, row['trial']
            if key not in evaluated:
                evaluated[key] = study.score(theta, q, y[2])
            scores.append(dict(**meta, **row, policy=policy, n_test=sum(map(len, y[2])),
                               **evaluated[key]))
    return scores, history


if __name__ == '__main__':
    ap = ArgumentParser(description=__doc__)
    ap.add_argument('version', choices=VERSIONS)
    ap.add_argument('--cache', default='.cache')
    ap.add_argument('--out', type=Path, default=Path('results/voice11'))
    ap.add_argument('--bases', type=int, nargs='+', default=BASES)
    ap.add_argument('--runs', type=int, default=RUNS)
    ap.add_argument('--validation-only', action='store_true')
    args = ap.parse_args()
    if min(args.bases) < 0 or args.runs < 1 or any(b-a < args.runs for a, b in
            zip(sorted(args.bases), sorted(args.bases)[1:])):
        ap.error('Use nonoverlapping nonnegative batches and a positive run count')
    data = voice_prior.transform(load(NAME, args.cache))
    args.out.mkdir(parents=True, exist_ok=True)
    for base in args.bases:
        prefix = f'{args.version}_{base}' + ('_dev' if args.validation_only else '')
        dest, log = [args.out/(prefix+suffix) for suffix in ('.csv', '_trials.csv')]
        if dest.exists() or log.exists():
            ap.error('Choose fresh paths')
        tests, trace = [], []
        for seed in range(base, base+args.runs):
            scores, history = run(data, seed, args.version, development=args.validation_only)
            tests.extend(scores)
            trace.extend(history)
            save(log, trace)
            save(dest, tests)
            print(args.version, seed, flush=True)
