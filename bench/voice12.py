"""MMTPL training-graph transport and repeated-score stabilization. See voice12.md."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

import voice11
from balance_check import balance
from fast_models import combine, dot, fit, objective, parameters
from repeated import load
from residual_step import fold, grid, train
from transfer_step import joint_correction
from tune import save
from voice11 import NAME, VERSIONS, voice_prior, voice9

BASES = (1290270, 1300270, 1310270)
RUNS = 20
STRESS = 1200283
ARMS = ('v11', 'v11_local', 'global', 'no_stabilization', 'local', 'full')
LOG = ('pilot proposal accepted unbalanced scale initial alternating steps adjustment '
       'final shared individual graph_norm center_error repeated_tasks plateau_norm').split()


def repeated_scores(targets):
    """Return a bounded concentration weight and centered modal score per task."""
    values = []
    for y in targets:
        unique, counts = np.unique(y, return_counts=True)
        peak = counts.argmax()
        weight = np.clip(4*(counts[peak]/len(y)-.375), 0., 1.)
        values.append((weight, unique[peak]))
    return np.array(values).T


def changes(g, u, z, cache):
    """Construct separate graph and plateau directions in effective loading space."""
    w = cache['transport'][0]
    if 'response_mass' not in cache:
        cache['response_mass'] = repeated_scores(g.ys)
        x2 = dot(g.x, g.x)
        cache['graph_norms'] = x2, np.maximum(w.T@x2, .5)
    x2, scale = cache['graph_norms']
    t, c = cache['response_mass']
    x, a = g.x, u[g.task]
    err = g.y-dot(x, w@parameters(g, u, z))
    raw = w.T@(err[:, None]*x)
    tangent = (raw-x*(dot(x, raw)/x2)[:, None])/scale[:, None]
    # A damped inverse can break orthogonality. Project again in loading space.
    local = tangent*a/(a*a+.00025)
    design = x*a
    local -= design*(dot(design, local)/np.maximum(dot(design, design), 1e-10))[:, None]
    local *= .75
    deviation = np.max(np.abs(dot(design, local)))
    if not np.isfinite(deviation) or deviation > 1e-8:
        raise ArithmeticError('Center projection failed')
    # Apply identical effective shifts to both parameterizations.
    stable = -(.375/8)*t[g.task, None]*combine(g, z)
    stable[:, -1] += t[g.task]*c[g.task]*a[:, -1]/(8*(a[:, -1]**2+1e-5))
    return local, stable, deviation, np.count_nonzero(t)


def refine(g, p, state, start, cache, part, *, ablate=False, capture=None):
    a, cfg = state['a'], state['cfg']
    b = start['moved']
    if part == 'full':
        init = voice11.consensus(g, b)
        unbalanced = objective(g, a, init, cfg)[0]
        if unbalanced > start['proposal']:
            init, unbalanced = b, start['proposal']
    elif part == 'local':
        init = fold(g, b)
        unbalanced = objective(g, a, init, cfg)[0]
    else:
        raise ValueError(part)
    # Half step in log scale towards the minimum along the scaling orbit.
    _, optimal = balance(g, cfg, (a, init), part)
    scale = np.sqrt(optimal)
    info = {}
    _, history = fit(g, cfg, part, initial_pair=(a*scale, init/scale), rate=.0625,
                     local_fraction=p.fraction, diagnostics=info, keep_factors=True)
    if (not np.isfinite(history).all() or np.any(np.diff(history) > 0)
            or history[0] > unbalanced*(1+1e-12)):
        raise ArithmeticError('Starting balance or refinement increased the objective')
    u, v = info['pair']
    delta = voice11.adjust(g, u, v, start['slope'], part)
    local, stable, err, count = changes(g, u, v+delta, cache)
    delta[g.T:] += local
    result = {}
    if ablate:
        raw, _, _ = joint_correction(g, cfg, u, v, delta, history[0])
        result['no_stabilization'] = parameters(g, u, raw), {}
    delta[g.T:] += stable
    z, step, loss = joint_correction(g, cfg, u, v, delta, history[0])
    if not (0 <= loss <= history[0]) or (part == 'local' and z[:g.T].any()):
        raise ArithmeticError('Invalid objective or ablation')
    if capture is not None:
        capture.update(factors=u, loadings=z)
    result[part] = parameters(g, u, z), dict(
        pilot=start['pilot'], proposal=start['proposal'], accepted=start['accepted'],
        unbalanced=unbalanced, scale=scale, initial=history[0], alternating=history[-1],
        steps=len(history)-1, adjustment=step, final=loss, shared=np.linalg.norm(z[:g.T]),
        individual=np.linalg.norm(z[g.T:]), graph_norm=np.linalg.norm(local),
        center_error=err, repeated_tasks=count, plateau_norm=np.linalg.norm(stable))
    return result


def models(study, p, cache, version, *, full_only=False):
    """Share a single training pilot. A cache belongs to one fold and version."""
    if study.name != NAME or study.g.d != 17 or version not in VERSIONS:
        raise ValueError('Expected the Parkinsons MMTPL design')
    if cache.setdefault('voice12_version', version) != version:
        raise ValueError('Different feature pipelines need separate caches')
    state, start = {}, {}
    g = study.g
    base = train(study, p, cache, capture=state, parts=() if full_only else ('global',))
    ref = voice11.update(g, p, state, cache, version, state['proposal'][1][g.T:],
                         () if full_only else ('full', 'local'), capture=start)
    result = refine(g, p, state, start, cache, 'full', ablate=not full_only)
    if not full_only:
        result.update(refine(g, p, state, start, cache, 'local'))
        result['v11'] = ref['full'][0], {}
        result['v11_local'] = ref['local'][0], {}
        result['global'] = base['global'][0], {}
    return result


def search(study, val, truth, version):
    return voice11.search_paired(study, val, truth, version, grid(NAME), ARMS, models)


def run(data, seed, version, *, development=False):
    return voice11.run_paired(data, seed, version, search, development=development)


def cli(run, description, destination, bases):
    """Shared CLI for paired studies with the same two pipelines and stress split."""
    ap = ArgumentParser(description=description)
    ap.add_argument('version', choices=VERSIONS)
    ap.add_argument('--cache', default='.cache')
    ap.add_argument('--out', type=Path, default=Path(destination))
    ap.add_argument('--bases', type=int, nargs='+', default=bases)
    ap.add_argument('--runs', type=int, default=RUNS)
    ap.add_argument('--validation-only', action='store_true')
    ap.add_argument('--stress', action='store_true', help='Separate retrospective v11 split')
    args = ap.parse_args()
    if args.stress:
        args.bases, args.runs = [STRESS], 1
    if min(args.bases) < 0 or args.runs < 1 or any(b-a < args.runs for a, b in
            zip(sorted(args.bases), sorted(args.bases)[1:])):
        ap.error('Use nonoverlapping nonnegative batches and a positive run count')
    data = voice_prior.transform(load(NAME, args.cache))
    args.out.mkdir(parents=True, exist_ok=True)
    for base in args.bases:
        prefix = ('stress_' if args.stress else '')+f'{args.version}_{base}' + ('_dev' if args.validation_only else '')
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


if __name__ == '__main__':
    cli(run, __doc__, 'results/voice12', BASES)
