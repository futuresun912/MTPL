"""Parity with one original MMTPL fit per task, with and without native kernels."""
import os
from unittest.mock import patch

import numpy as np

from fast_models import Graph, fit
from isolated import batch
from ratings19 import GRID


def check(xs, ys):
    graphs = [Graph([x], [y], 'MMTPL') for x, y in zip(xs, ys, strict=True)]
    for p in GRID:
        expected = np.vstack([fit(g, p, 'local', rate=.5)[0] for g in graphs])
        actual = batch(xs, ys, p)
        np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-12)
        single = batch(xs[-1:], ys[-1:], p)
        np.testing.assert_allclose(single, actual[-len(single):], rtol=1e-13, atol=1e-14)


def test_isolated():
    rng = np.random.default_rng(19003)
    x = rng.integers(-1, 2, size=(10, 14, 6)).astype(float)
    x[:, :, -1] = 1.
    x[0, :8] = x[0, 0]
    y = rng.normal(size=x.shape[:2])*np.linspace(0, 3, len(x))[:, None]
    y -= y.mean(axis=1, keepdims=True)
    check(x, y)
    names = ('MTPL_EDGE_LIB', 'MTPL_PROX_LIB', 'MTPL_FACTOR_LIB')
    if any(os.environ.get(k) for k in names):
        with patch.dict(os.environ, {k: '' for k in names}):
            check(x, y)


if __name__ == '__main__':
    test_isolated()
    print('All six isolated fits match the one-task MMTPL solver.')
