"""Offline validation selection, initializations and test-set isolation checks."""
import numpy as np
import optuna

from audit_levels import verify
from robust_checks import selection, combined_fit
from voice import run as voice_run, whiten
from water import run as water_run, robust_slopes, indicators


def main():
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    state = np.random.default_rng(511)
    x = np.exp(state.normal(size=(50, 6)))
    y = state.normal(size=(4, 50))
    plain, robust = robust_slopes(np.column_stack((x, np.ones(50))), y.T, 64.)
    assert plain.shape == robust.shape == (7, 4)
    assert np.isfinite(robust).all() and not np.allclose(plain, robust)
    try:
        indicators(([-x]*4, list(y)))
    except ValueError:
        pass
    else:
        raise AssertionError('Invalid WQ data accepted')
    z = np.column_stack((x, np.ones(50)))
    a, v, _ = whiten([z[:35]], [z[35:45]], [z[45:]])
    b, w, _ = whiten([z[:35]], [z[35:45]], [z[45:]*100])
    np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(v, w)
    seed = 23
    for name, run in [('WQ', water_run), ('Parkinsons', voice_run)]:
        rng = np.random.default_rng(seed)
        shifted = y.copy()
        for i in range(len(y)):
            if not i or name != 'WQ':
                test = rng.permutation(len(x))[45:]
            shifted[i, test] += 100
        primary = ([x]*4, list(y))
        alt = ([x]*4, list(shifted))
        left, trials = run(primary, seed, extra=1)
        right, other = run(alt, seed, extra=1)
        for l, r in zip(trials, other, strict=True):
            assert all(l[k]==r[k] for k in l if k!='fit_s')
        verify(left, trials, [seed], 9, False)
        chosen = selection(trials, name, [seed], 9)
        for l, r in zip(left + combined_fit(primary, name, seed, chosen),
                        right + combined_fit(alt, name, seed, chosen), strict=True):
            assert l['trial']==r['trial'] and l['initial']==r['initial']
            assert l['final']==r['final'] and r['rmse']>l['rmse']+90
        for bad in (trials[:-1], [dict(t, rmse=0.) for t in trials]):
            try:
                selection(bad, name, [seed], 9)
            except ValueError:
                pass
            else:
                raise AssertionError('Bad validation history accepted')
    print('WQ and voice starts, validation and held-out response isolation passed.')


if __name__ == '__main__':
    main()
