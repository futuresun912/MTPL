"""Matched loading budgets for the two MMTPL levels. See voice13.md."""
import numpy as np

import voice11
import voice12
from balance_check import balance
from fast_models import dot, objective, parameters
from residual_step import fold, grid, train
from voice12 import NAME, RUNS, STRESS, VERSIONS, voice9, voice_prior

BASES = (1360270, 1370270, 1380270)
ARMS = ('global', 'v12_local', 'v12', 'local', 'full')
LOG = voice12.LOG + ('sparse_loss kept total pruned limit effective_zeros '
                     'sparse_l1 dense_l1 folded_l1 sparse_shared').split()


def smallest(scores, k):
    """Select exactly k positions, breaking ties in row-major order."""
    flat = scores.ravel()
    if not 0 <= k <= flat.size or not np.isfinite(flat).all():
        raise ValueError('Invalid budget or score')
    if k == 0:
        return np.zeros(scores.shape, bool)
    cutoff = np.partition(flat, k-1)[k-1]
    mask = flat < cutoff
    mask[np.flatnonzero(flat == cutoff)[:k-np.count_nonzero(mask)]] = True
    return mask.reshape(scores.shape)


def compress(g, a, b, cfg, part, bound):
    """Try two sparse warm proposals against the final dense objective.

    The intercept compensates a deleted slope only at its own training row.
    Count every task slot against the joint budget, even if it is zero.
    """
    if part not in ('full', 'local') or (part == 'local' and b[:g.T].any()):
        raise ValueError('Expected a joint fit or zero task loadings')
    if not np.isfinite(bound) or bound < 0:
        raise ValueError('Invalid objective bound')
    x, factors = g.x[:, :-1], a[g.task]
    slopes = b[g.T:, :-1]
    # Interpolate between loading magnitude and effective slope magnitude.
    scores = np.abs(slopes)*np.sqrt(np.sqrt(np.abs(factors[:, :-1])))
    reserve = g.T*g.d if part == 'full' else 0
    for divisor in (2, 4):
        k = slopes.size//divisor + reserve
        if k > slopes.size or k == 0:
            continue
        mask = smallest(scores, k)
        trial = b.copy()
        trial[g.T:, :-1][mask] = 0.
        missing = dot(x*factors[:, :-1], slopes-trial[g.T:, :-1])
        h = factors[:, -1]
        trial[g.T:, -1] += missing*h/(h*h+1e-4)
        (u, z), _ = balance(g, cfg, (a, trial), part)
        loss = objective(g, u, z, cfg)[0]
        if np.isfinite(loss) and 0 <= loss <= bound:
            return u, z, loss, k
    return a, b, bound, 0


def sparse_fit(g, cfg, part, pair, log, capture=None):
    a, b = pair['factors'], pair['loadings']
    u, z, loss, k = compress(g, a, b, cfg, part, log['final'])
    if capture is not None:
        capture[part] = u, z
    theta = parameters(g, u, z)
    slopes = z[g.T:, :-1]
    kept = np.count_nonzero(slopes)
    pruned = np.count_nonzero(b[g.T:, :-1])-kept
    if not (0 <= pruned <= k and kept <= slopes.size-k and np.isfinite(theta).all()):
        raise ArithmeticError('Invalid sparse fit')
    return theta, dict(log, sparse_loss=loss, kept=kept, total=slopes.size, pruned=pruned,
                       limit=k, effective_zeros=slopes.size-np.count_nonzero(theta[:, :-1]),
                       sparse_l1=np.abs(z).sum(), dense_l1=np.abs(b).sum(),
                       folded_l1=np.abs(fold(g, z)).sum(), sparse_shared=np.linalg.norm(z[:g.T]))


def models(study, p, cache, version, *, full_only=False, capture=None):
    """Compute a single pilot and reuse each v12 fit for its sparse counterpart."""
    g = study.g
    if study.name != NAME or g.d != 17 or version not in VERSIONS:
        raise ValueError('Expected a Parkinsons MMTPL design')
    if cache.setdefault('voice13_source', (g, version)) != (g, version):
        raise ValueError('Use a fresh cache for each training fold and pipeline')
    state, start = {}, {}
    base = train(study, p, cache, capture=state, parts=() if full_only else ('global',))
    voice11.update(g, p, state, cache, version, state['proposal'][1][g.T:], (), capture=start)
    out = {} if full_only else {'global': (base['global'][0], {})}
    for part in (('full',) if full_only else ('full', 'local')):
        pair = {}
        theta, log = voice12.refine(g, p, state, start, cache, part, capture=pair)[part]
        if not full_only:
            out['v12' if part == 'full' else 'v12_local'] = theta, {}
        out[part] = sparse_fit(g, state['cfg'], part, pair, log, capture)
    return out


def search(study, val, truth, version):
    return voice11.search_paired(study, val, truth, version, grid(NAME), ARMS, models)


def run(data, seed, version, *, development=False):
    return voice11.run_paired(data, seed, version, search, development=development)


if __name__ == '__main__':
    voice12.cli(run, __doc__, 'results/voice13', BASES)
