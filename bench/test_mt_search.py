"""Offline checks for mt_search. No external data or native modules needed."""
import numpy as np
import optuna
from mt_search import NAMES, mixed_start, voice_features, voice_ratios, offset_lags, experiment


def check_mixed():
    rng = np.random.default_rng(11)
    xs = [np.column_stack((rng.normal(size=(n, 4)), np.ones(n))) for n in (5, 8, 14)]
    ys = [rng.normal(size=len(x)) for x in xs]
    d = xs[0].shape[1]
    for delta in (0., 5.):
        # Stack all tasks and a shared vector in one dense linear system.
        h = np.zeros(((len(xs)+1)*d,)*2)
        b = np.zeros(len(h))
        h[:d, :d] = .001*np.eye(d)
        penalty = np.diag([10.]*(d-1) + [delta])
        for k, (x, y) in enumerate(zip(xs, ys), 1):
            s = slice(k*d, (k+1)*d)
            h[:d, :d] += penalty
            h[s, s] = x.T@x + penalty
            h[s, :d] = h[:d, s] = -penalty
            b[s] = x.T@y
        ref = np.linalg.solve(h, b)[d:].reshape(len(xs), d)
        np.testing.assert_allclose(mixed_start(xs, ys, 10., delta), ref, atol=1e-11)


def check_features():
    raw = np.arange(1., 33.).reshape(2, 16)
    saved = raw.copy()
    labels = [np.zeros(len(raw))]
    mapped, same = voice_ratios(([raw], labels))
    assert same is labels and mapped[0].shape == raw.shape
    np.testing.assert_array_equal(raw, saved)
    np.testing.assert_allclose(mapped[0][:, 4], raw[:, 0]/raw[:, 1])
    np.testing.assert_allclose(mapped[0][:, 10], raw[:, 7]/raw[:, 9])
    x = np.array([[0., 3., 1.], [0., 3., 1.], [1., 3., 1.], [2., 3., 1.]])
    q = np.array([[-5., 3., 1.], [2.5, 3., 1.]])
    a, b = voice_features([x], [q], True)
    np.testing.assert_array_equal(a[0][0], a[0][1])
    np.testing.assert_array_equal(b[0], a[0][[0, -1]])
    np.testing.assert_array_equal(a[0][:, 1:], x[:, 1:] - [3., 0.])
    np.testing.assert_allclose(offset_lags([x, x], [x[:, 0], x[:, 0]]), 0.)
    assert x[0, 1] == 3. and q[0, 0] == -5.


def check_isolation():
    seed = 142
    rng = np.random.default_rng(139)
    xs = [rng.normal(size=(20, 12)) for _ in range(4)]
    ys = [x[:, 1] + rng.normal(size=20) for x in xs]
    perm = np.random.default_rng(seed)
    altered = [y.copy() for y in ys]
    for y in altered:
        y[perm.permutation(len(y))[16:]] += 100.
    for name in NAMES:
        row, logs = experiment((xs, ys), name, seed, extra=1)
        changed, other = experiment((xs, altered), name, seed, extra=1)
        assert len(logs) == len(other) == 9
        for a, b in zip(logs, other):
            for key in ('validation', 'factor', 'fusion', 'l1', 'initial', 'final'):
                np.testing.assert_allclose(a[key], b[key], rtol=1e-12)
            assert a['initial'] >= a['warm_objective'] >= a['final']
        assert row[0]['index'] == changed[0]['index'] == np.argmin([r['validation'] for r in logs])
        assert changed[0]['rmse'] > row[0]['rmse'] + 90


if __name__ == '__main__':
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    check_mixed()
    check_features()
    check_isolation()
    print('Partially pooled starts, feature transforms and test isolation passed.')
