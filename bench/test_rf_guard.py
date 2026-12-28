"""Small offline tests of robust starts, both backends and held-out isolation."""
from dataclasses import replace
import os

import numpy as np
import optuna

from large import neighbors, plans, train
from rf_guard import guarded_start, run


def main():
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    rng = np.random.default_rng(22)
    seed = 271
    x = rng.normal(size=(400, 8))
    x[:, -1] = 1.
    y = rng.uniform(-1., 1., size=(3, len(x)))
    y[1, 3] = 1000.
    edges = neighbors(x, x, True)
    p = plans('RF1')[1]

    def fit(local, steps, warm=guarded_start):
        return train(x, y, edges, replace(p, outer=steps), warmup=warm, local_only=local)

    def slopes(model):
        a, u, v, _ = model
        return a[:, None] * (u[:, None] + v)

    # Guarding the derivatives should not change the initial fitted values.
    ordinary, guarded = slopes(fit(False, 0, None)), slopes(fit(False, 0))
    np.testing.assert_allclose(np.einsum('tnd,nd->tn', ordinary, x),
                               np.einsum('tnd,nd->tn', guarded, x), atol=1e-10)
    np.testing.assert_allclose(guarded, slopes(fit(True, 0)), atol=1e-10)
    native = os.environ.pop('MTPL_LARGE_LIB', None)
    try:
        references = [fit(local, 2) for local in (False, True)]
    finally:
        if native:
            os.environ['MTPL_LARGE_LIB'] = native
    for local, reference in enumerate(references):
        candidate = fit(bool(local), 2)
        assert bool(np.count_nonzero(candidate[1])) == (not local)
        assert len(candidate[-1]) == 3 and np.all(np.diff(candidate[-1]) <= 0)
        for actual, expected in zip(candidate, reference, strict=True):
            np.testing.assert_allclose(actual, expected, atol=1e-8, rtol=1e-9)

    raw = ([x[:, :-1]] * 3, list(y))
    chosen, trials = run(raw, seed, extra=1)
    test = np.random.default_rng(seed).permutation(len(x))[round(.9*len(x)):]
    y[:, test] += 1e5
    repeated, replay = run(raw, seed, extra=1)
    for a, b in zip(trials, replay, strict=True):
        for key in ('mode', 'trial', 'init', 'ridge', 'factor', 'l1', 'fusion',
                    'local', 'val_rmse', 'val_nmse', 'score', 'final'):
            assert a[key] == b[key], key
    for row, other in zip(chosen, repeated, strict=True):
        scores = [r['score'] for r in trials if r['mode'] == row['mode']]
        assert len(scores) == 5 and row['trial'] == other['trial'] == np.argmin(scores)
        assert other['rmse'] > row['rmse'] + 1e4
        np.testing.assert_allclose(np.mean([row[f'nmse_{i+1}'] for i in range(3)]),
                                   row['nmse'])
    print('RF1 initialization, paired tuning and held-out label checks passed.',
          'Verified native/Python agreement.' if native else 'Python only.')


if __name__ == '__main__':
    main()
