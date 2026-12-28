"""Offline checks for the Computer warm start and matched selections."""
import numpy as np

from audit_levels import verify
from computer5 import robust_prior, run
from computer5_refit import run as refit_run, winners


def main():
    rng = np.random.default_rng(1012)
    x = rng.normal(size=(6, 30, 5))
    x[:, :, -1] = 1
    y = rng.normal(size=(6, 30))
    base = robust_prior(x, y, .25, 4)
    changed = robust_prior(x[::-1, ::-1], y[::-1, ::-1], .25, 4)
    np.testing.assert_allclose(base, changed[::-1], atol=1e-11)
    np.testing.assert_allclose(robust_prior(x, y+3, .25, 4),
                               base+np.array([0, 0, 0, 0, 3]), atol=1e-11)
    const = robust_prior(x, np.ones_like(y)*2, .25, 4)
    np.testing.assert_allclose(const, np.tile([0, 0, 0, 0, 2], (6, 1)))

    # The first posterior update is Gaussian, before covariance shrinkage.
    scale = np.sqrt((y.var(1)+.25*y.var(1).mean())/1.25).clip(.25)
    z = (y-y.mean())/scale[:, None]
    g = x.reshape(-1, 5)
    prior = np.linalg.solve(g.T@g+.001*np.eye(5), g.T@z.ravel())
    sigma = ((z.ravel()-g@prior)**2).mean()
    ridge = sigma/(sigma/5+1e-8)
    expected = np.array([np.linalg.solve(a.T@a+ridge*np.eye(5), a.T@b+ridge*prior)
                         for a, b in zip(x, z)])*scale[:, None]
    expected[:, -1] += y.mean()
    np.testing.assert_allclose(robust_prior(x, y, .25, 4, 1), expected, atol=1e-12)

    seed = 51
    state = np.random.default_rng(seed)
    shifted = y.copy()
    for i in range(len(y)):
        shifted[i, state.permutation(y.shape[1])[27:]] += 100
    raw = list(x[:, :, :-1])
    selected, log = run((raw, list(y)), seed, 1)
    other, history = run((raw, list(shifted)), seed, 1)
    for a, b in zip(log, history, strict=True):
        assert all(a[k] == b[k] for k in a if k != 'fit_s')
    for a, b in zip(selected, other, strict=True):
        assert a['trial'] == b['trial'] and b['rmse'] > a['rmse']+90
    verify(selected, log, [seed], 9, False)
    choices = winners(log, seed, 9)
    try:
        winners([dict(row, rmse=0.) for row in log], seed, 9)
    except ValueError:
        pass
    else:
        raise AssertionError('Test fields should be refused during selection')
    a = refit_run((raw, list(y)), seed, choices)
    b = refit_run((raw, list(shifted)), seed, choices)
    for old, new in zip(a, b, strict=True):
        assert old['n_train'] == 6*27
        assert all(old[k] == new[k] for k in ('trial', 'initial', 'final', 'scale'))
        assert new['rmse'] > old['rmse']+90
    print('Computer initialization, invariance, budget and test isolation checks passed.')


if __name__ == '__main__':
    main()
