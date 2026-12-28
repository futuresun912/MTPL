"""Training-only acoustic metric for the Parkinsons MMTPL experiment.

Use transform before partition as in voice_prior. The learned 16-dimensional
linear map affects training, graph construction and query coordinates.
"""
import numpy as np
from scipy.linalg import eigh

from voice_prior import VoicePrior, transform, voice_features


def repeat_map(train, train_y, *, regularization=.012, power=3):
    """Emphasize acoustic contrasts stable within short tied-score groups.

    Pool within-group scatter only for groups of 2 to 6 observations within
    the same training subject. Longer ties can span many recording sessions.
    A tie does not establish that two rows came from a single session.
    """
    z = np.vstack(train)[:, :-1]
    if z.shape[1] != 16 or not all(np.all(x[:, -1] == 1.) for x in train):
        raise ValueError('Expected 16 acoustic coordinates and an intercept')
    scatter = np.zeros((16, 16))
    df = 0
    for x, y in zip(train, train_y, strict=True):
        if y.shape != (len(x),) or not np.isfinite(y).all():
            raise ValueError('Expected one finite training score per row')
        _, index, counts = np.unique(y, return_inverse=True, return_counts=True)
        index = index.ravel()
        keep = (counts >= 2) & (counts <= 6)
        sums = np.zeros((len(counts), 16))
        np.add.at(sums, index, x[:, :-1])
        residual = (x[:, :-1] - (sums/counts[:, None])[index])[keep[index]]
        scatter += residual.T @ residual
        df += int((counts[keep]-1).sum())
    if df < 16:
        return np.eye(16)
    ridge = regularization*np.eye(16)
    ratio, basis = eigh(z.T@z/len(z)+ridge, scatter/df+ridge)
    mapping = basis*ratio**power
    return mapping/max(np.std(z@mapping), 1e-10)


def acoustic_coordinates(train_x, query_x, train_y):
    """Apply one training metric to both training and held-out ranks."""
    train, query = voice_features(train_x, query_x, True)
    mapping = repeat_map(train, train_y)

    def apply(blocks):
        return [np.column_stack((x[:, :-1]@mapping, x[:, -1])) for x in blocks]

    return apply(train), apply(query)


def prepare(train_x, train_y, query_x):
    x, q = acoustic_coordinates(train_x, query_x, train_y)
    return VoicePrior(x, train_y), q


def check():
    """Verify training statistics, unchanged query mapping and the fallback."""
    rng = np.random.default_rng(910)
    train = [np.column_stack((rng.normal(size=(40, 16)), np.ones(40))) for _ in range(3)]
    y = [np.repeat(np.arange(10.), 4) for _ in train]
    mapped, q = acoustic_coordinates(train, train, y)
    holdout = [v[:6].copy() for v in train]
    other, partial = acoustic_coordinates(train, holdout, y)
    for a, b, c, d in zip(mapped, other, q, partial, strict=True):
        np.testing.assert_array_equal(a, b)
        np.testing.assert_allclose(a, c)
        np.testing.assert_allclose(a[:6], d)
        assert np.linalg.matrix_rank(a) == 17
    np.testing.assert_array_equal(repeat_map(train, [np.arange(40) for _ in train]), np.eye(16))
    np.testing.assert_array_equal(repeat_map(train, [np.zeros(40) for _ in train]), np.eye(16))
    print('Voice metric, short score groups and query isolation passed.')


if __name__ == '__main__':
    check()
