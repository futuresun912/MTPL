"""Offline tests of Eqs. (8), (12), graph gradient and paired validation."""
import numpy as np
from scipy.spatial.distance import cdist

from audit_half import check
from fast_models import Graph, Params, fit, objective
from half_pair import edge_ratios, run


def main():
    rng = np.random.default_rng(841)
    z = np.column_stack((rng.normal(size=(10, 4)), np.ones(10)))
    z[1] = z[0]
    g = Graph([z]*3, list(rng.normal(size=(3, 10))), 'MMTPL')
    # Independent ordered-pair dense reference, with an actual distance tie.
    dist = cdist(z, z)
    np.fill_diagonal(dist, np.inf)
    raw = np.exp(-.01*dist)*(dist <= np.sort(dist, axis=1)[:, 4, None])
    w = np.zeros((g.T+g.n,)*2)
    w[g.T:,g.T:] = np.kron(np.eye(g.T), .5*(raw+raw.T))
    w[:g.T,:g.T] = 1.-np.eye(g.T)
    a = rng.normal(size=(g.T,g.d))
    f = rng.normal(size=(g.n+g.T,g.d))
    f[g.T+1] = f[g.T]
    err = ((f[g.T:] + f[g.task])*a[g.task]*g.x).sum(axis=1)-g.y
    p = Params(.25, 0, .5, .25, .05, .01)
    direction = rng.normal(size=f.shape)
    for power in (1., .5):
        graph = g.with_power(power)
        assert g.p == 1. and graph.w is g.w
        value, lengths = objective(graph, a, f, p)
        penalty = ((w*cdist(f, f))**power).sum()**(1/power)
        expected = (err@err + p.factor*np.linalg.norm(a, axis=0).sum()
                    + p.fusion*penalty + p.l1*np.abs(f).sum())
        np.testing.assert_allclose(value, expected, rtol=1e-13)
        lap, degree = graph.laplacian(lengths, p.fusion, p.smooth)
        np.testing.assert_allclose(lap.diagonal(), degree)
        def smoothed(b):
            return p.fusion*((w*np.hypot(cdist(b, b), p.smooth))**power).sum()**(1/power)
        h = 1e-5
        numeric = (smoothed(f+h*direction)-smoothed(f-h*direction))/(2*h)
        np.testing.assert_allclose(numeric, ((lap@f)*direction).sum(), rtol=1e-7, atol=1e-7)
        info = {}
        _, hist = fit(graph, p, initial_pair=(a,f), diagnostics=info, keep_distances=True)
        assert np.isfinite(hist).all() and (np.diff(hist) <= 0).all()
        assert not np.array_equal(info['edge_distances'], lengths)
    zero = np.zeros(3)
    assert edge_ratios(zero, zero)['short_ratio'] is None
    assert edge_ratios(np.arange(5.), np.arange(5.)*.5)['long_ratio'] == .5
    try:
        Graph([z]*3, g.ys, 'MTPL').with_power(.5)
    except ValueError:
        pass
    else:
        raise AssertionError('Half power accepted for MTPL')
    x = rng.normal(size=(450, 5))
    y = rng.normal(size=(450, 2))
    changed = y.copy()
    seed = 57
    changed[np.random.default_rng(seed).permutation(len(y))[:200]] += 500.
    for name in ('SARCOS', 'RF1'):
        rows, trials = run(x, y, name, seed, 50, edges=True)
        check(trials, rows)
        altered, others = run(x, changed, name, seed, 50, edges=True)
        for prev, new in zip(trials, others, strict=True):
            assert all(prev[k] == new[k] for k in prev if k != 'fit_s')
        for prev, new in zip(rows, altered, strict=True):
            assert prev['trial'] == new['trial'] and new['test_rmse'] > prev['test_rmse']+400
    print('Passed directed graph, smoothed gradient, descent and test-label isolation checks.')


if __name__ == '__main__':
    main()
