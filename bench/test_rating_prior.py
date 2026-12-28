"""Offline checks for the Computer rating initializer and fixed search."""
import numpy as np

from computer5 import robust_prior
from fast_models import native_predict, parameters, queries
from rating_prior import design_coordinates, plans, prepare, rating_slopes, reliability


def test_reliability():
    # Groups are defined across tasks, and each task has its own variance.
    index = np.array([0, 1, 2, 2, 1, 0])
    count = np.bincount(index)
    error = np.array([[4., 2., .5], [3., 4., 12.]])
    h = reliability(index, count, error, np.array([2., 4.]))
    expected = ((np.array([5., 2., 1.])+30)/32)**.75
    np.testing.assert_allclose(h, [expected, expected[::-1]])


def test_prior():
    rng = np.random.default_rng(111)
    x = rng.normal(size=(7, 10, 4))
    x[:, :, -1] = 1
    y = rng.normal(size=(7, 10))
    # Before changing the posterior iteration, reproduce the Gaussian update
    # in the older Computer implementation, then calibrate in rating units.
    old = robust_prior(x, y, .5, 2., iterations=1)
    s = y.var(1)
    scale = np.sqrt((s+.5*s.mean())/1.5).clip(.25)
    v = old[:, :-1]/scale[:, None]
    expected = old.copy()
    v = v.mean(0) + (v-v.mean(0))*(.65+.45*v.var(0)/(.08**2+v.var(0)))
    expected[:, :-1] = v*scale[:, None]
    expected[:, -1] += .5*(y-(x*expected[:, None]).sum(2)).mean(1)
    np.testing.assert_allclose(rating_slopes(x, y, .5, 2., iterations=1), expected)
    w = rating_slopes(x, y, .5, 2.)
    copy = rating_slopes(x[::-1, ::-1], y[::-1, ::-1]+3, .5, 2.)
    w[:, -1] += 3
    np.testing.assert_allclose(copy[::-1], w)
    constant = rating_slopes(x, np.full_like(y, 4.), .5, 2.)
    np.testing.assert_allclose(constant[:, :-1], 0.)
    np.testing.assert_allclose(constant[:, -1], 4.)


def test_design():
    rng = np.random.default_rng(17)
    design = np.column_stack((rng.normal(size=(20, 4)), np.ones(20)))
    x = [rng.permutation(design)[:14] for _ in range(11)]
    y = list(rng.normal(size=(11, 14)))
    original = np.stack(x)
    unseen = design[:1].copy()
    unseen[:, :-1] += 3.
    q = [np.vstack((v[0], unseen)) for v in x]
    a, b = design_coordinates(x, y, q)
    alt, _ = design_coordinates(x, y, [unseen]*len(x))
    np.testing.assert_array_equal(x, original)
    np.testing.assert_array_equal(a, alt)
    np.testing.assert_array_equal(np.stack(a)[:, 0], np.stack(b)[:, 0])
    w = rating_slopes(x, y, .5, 2.)
    s = (.005+np.mean(w[:, :-1]**2, axis=0))**.125
    np.testing.assert_allclose(b[0][-1, :-1], unseen[0, :-1]*s/np.sqrt(np.mean(s*s)))
    assert np.all(np.stack(a)[:, :, -1] == 1.)
    flat, test = design_coordinates(x, [np.zeros(14)]*len(x), q)
    np.testing.assert_allclose(flat, x)
    np.testing.assert_allclose(test, q)


def test_profiles():
    rng = np.random.default_rng(231)
    designs = np.column_stack((rng.normal(size=(20, 5)), np.ones(20)))
    xs = [rng.permutation(designs) for _ in range(8)]
    options = plans()
    assert len({(p.strength, p.noise, p.residual) for p in options}) == len(options) == 14
    for n in (12, 14, 16):
        x, y = [a[:n] for a in xs], list(rng.normal(size=(8, n)))
        q = [a[n:] for a in xs]
        study, transformed = prepare(x, y, q)
        assert transformed is q
        g = study.g
        query = queries(g, q)
        predictions = []
        for p in options:
            a, b = study.initialize(p)
            assert not b[g.T:, :-1].any()
            predictions.append(native_predict(parameters(g, a, b), query))
        assert len(np.unique(predictions, axis=0)) == 14 and len(study.cache) == 4
        p = options[0]
        initial = study.initialize(p)
        other, _ = prepare(x, y, [a*10 for a in q])
        for left, right in zip(initial, other.initialize(p)):
            np.testing.assert_array_equal(left, right)
        for part in ('full', 'global', 'local'):
            theta, info = study.model(p, part)
            assert np.isfinite(theta).all() and info['initial'] >= info['final']
            assert 0 <= info['target_steps'] <= p.params().outer
            assert 0 < info['factor_nnz'] <= info['factor_size']
            if part == 'global':
                assert info['local_nnz'] == 0
            for left, right in zip(initial, study.initialize(p)):
                np.testing.assert_array_equal(left, right)


if __name__ == '__main__':
    test_reliability()
    test_prior()
    test_profiles()
    test_design()
    print('Rating prior, profile uniqueness, query isolation and MMTPL levels passed.')
