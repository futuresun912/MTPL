"""Regression tests for MTPL starts, independent queries and input checks."""
from dataclasses import replace

import numpy as np

from fast_models import Graph, Params, dot, fit, metrics, native_predict, parameters
from fast_models import predict, queries, start


def test_rank():
    x = np.column_stack((np.arange(-4, 5), np.ones(9)))
    y = 1.5*x[:, 0]
    g = Graph([x], [y], 'MTPL')
    p = Params(.1, 0., 0., .01, .01, .01, rank=1, outer=10)
    theta, history = fit(g, p, part='global')
    assert np.mean((dot(theta, x)-y)**2) < 1e-5
    assert np.all(np.diff(history) <= 0)

    # Only the first two slopes lie in the span of the top two left
    # singular vectors. Preserve the third one and the zero slope too.
    w = np.diag([5., 3., 2., 0.])
    z = np.column_stack((x[:, 0], x[:, 0]**2, -x[:, 0], x[:, 1]))
    g = Graph([z]*4, [y]*4, 'MTPL')
    for rank in (1, 2, 3, 4):
        pair = start(g, replace(p, rank=rank), w)
        np.testing.assert_allclose(parameters(g, *pair), w[g.task], atol=1e-12)

    # With one direction, project the offset correction onto the task
    # slope. At zero slope the direction defaults to the intercept.
    w[0, -1] = 1.
    pair = start(g, replace(p, local=.5), w)
    actual = parameters(g, *pair)
    expected = .5*(y-z@w[0])[:, None]*w[0]/(w[0]@w[0])
    np.testing.assert_allclose(actual[:len(z)], w[0]+expected, atol=1e-12)
    np.testing.assert_allclose(actual[-len(z):, -1], .5*y)


def test_queries():
    # The first query has a tiny nonzero shift while the second still
    # needs many iterations. Early stopping must be independent.
    theta = np.array([[0.], [1.], [1.], [3.]])
    x = np.ones((2, 1))
    i, j = np.repeat(np.arange(2), 2), np.arange(4)
    w = np.array([1., 1.000003, 1., 1.1])
    alone = x[:1], i[:2], j[:2], w[:2]
    batch = x, i, j, w
    # For two scalar vertices the odds are multiplied by w1/w0
    # on every Weiszfeld iteration, starting from the weighted mean.
    odds = w[1]**61
    for solver in (predict, native_predict):
        pred = solver(theta, batch)
        np.testing.assert_array_equal(pred[:1], solver(theta, alone))
        np.testing.assert_allclose(pred[0], odds/(1+odds), atol=1e-12, rtol=0)
        np.testing.assert_allclose(solver(theta, (x, i, j, 1e-35*w)), pred, rtol=1e-12)
        for invalid in ((x, i, j, w[:, None]), (x, i, j.astype(float), w),
                        (x, i, j+1, w), (x, i[::-1], j, w), (x, i, j, w*0),
                        (x, i, j, w*np.nan), (x, i[:0], j[:0], w[:0]),
                        (np.ones((3, 1)), i*2, j, w), (x[:, :0], i, j, w)):
            with np.testing.assert_raises(ValueError):
                solver(theta, invalid)
        with np.testing.assert_raises(ValueError):
            solver(np.full_like(theta, np.inf), batch)


def test_validation():
    x, y = np.ones((5, 2)), np.arange(5.)
    for xs, ys in (([], []), ([x], []), ([x], [y[:, None]]),
                   ([x, x], [y[1:], np.r_[y, 2.]]), ([x], [y*np.nan]),
                   ([x.astype(complex)], [y]), ([x[:, :0]], [y])):
        with np.testing.assert_raises(ValueError):
            Graph(xs, ys, 'MMTPL')
    g = Graph([x], [y], 'MMTPL')
    for test in ([], [x, x], [x[:0]], [x[:, :1]], [x*np.inf]):
        with np.testing.assert_raises(ValueError):
            queries(g, test)
    p = Params(1., 0., 0., 1., .1, .1)
    for options in (dict(smooth=0), dict(outer=-1), dict(l1=np.nan),
                    dict(fusion=-1), dict(rank=0), dict(inner=.5)):
        with np.testing.assert_raises(ValueError):
            replace(p, **options)
    with np.testing.assert_raises(ValueError):
        fit(g, p, initial_slopes=np.ones((1, 2), complex))
    a, f = start(g, p)
    with np.testing.assert_raises(ValueError):
        fit(g, p, initial_pair=(a, f*np.nan))
    for pred in (y[:1], y[:, None], y*np.nan):
        with np.testing.assert_raises(ValueError):
            metrics([y], pred)


if __name__ == '__main__':
    test_rank()
    test_queries()
    test_validation()
    print('Passed rank, query independence, weight scaling and input checks.')
