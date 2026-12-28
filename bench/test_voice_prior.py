"""Deterministic checks of voice transforms, cached starts and restrictions."""
import numpy as np

from fast_models import parameters
from repeated import partition
from voice_prior import prepare, plans, transform


def main():
    rng = np.random.default_rng(1051)
    inputs = [np.exp(rng.normal(size=(n, 16))) for n in (41, 47, 53)]
    copied = [x.copy() for x in inputs]
    responses = [rng.normal(size=len(x)) for x in inputs]
    features, target = transform((inputs, responses))
    assert target is responses
    for original, x, z in zip(copied, inputs, features, strict=True):
        np.testing.assert_array_equal(original, x)
        inverse = z.copy()
        inverse[:, 1] = z[:, 0]-z[:, 1]
        inverse[:, 4] += z[:, 0]
        inverse[:, 6] += z[:, 5]
        inverse[:, 8] += z[:, 9]
        inverse[:, 10] += z[:, 9]
        np.testing.assert_allclose(np.exp(inverse), x, rtol=1e-12)
    for bad in (inputs[0][:, :-1], -inputs[0], np.full_like(inputs[0], np.nan)):
        try:
            transform(([bad], [responses[0]]))
        except ValueError:
            pass
        else:
            raise AssertionError('Invalid input accepted')

    x, y = partition(features, responses, 'Parkinsons', 'MMTPL', 950)
    s, q = prepare(x[0], y[0], x[1])
    other, _ = prepare(x[0], y[0], x[2])
    np.testing.assert_array_equal(s.g.x, other.g.x)
    np.testing.assert_array_equal(s.prior, other.prior)
    assert all(np.isfinite(a).all() and np.all(a[:, -1] == 1.) for a in q)
    grid = list(plans())
    assert len(grid) == len(set(grid)) == 14
    initial = []
    for plan in grid:
        a, b = s.initialize(plan)
        assert np.all(b[s.g.T:, :-1] == 0.)
        w = parameters(s.g, a, b)
        assert np.isfinite(w).all()
        np.testing.assert_array_equal(w, parameters(other.g, *other.initialize(plan)))
        assert not any(np.allclose(w, v) for v in initial)
        initial.append(w)
    for mode in ('full','local','global'):
        theta, info = s.model(grid[0], mode)
        assert np.isfinite(theta).all()
        assert 0 <= info['final'] <= info['initial']
        if mode == 'global':
            assert info['local_nnz'] == 0
        np.testing.assert_array_equal(initial[0], parameters(s.g, *s.initialize(grid[0])))
    print('Voice contrasts, query isolation, 14 unique starts and fitted modes passed.')


if __name__ == '__main__':
    main()
