"""Voice warm starts with log contrasts and a pooled random-slope prior.

Use transform before partition. prepare fits the midrank maps, pooled
transform and initializers on the training fold only. The target remains
motor UPDRS. The design contains 16 acoustic features plus the intercept.
"""
import numpy as np
from scipy.linalg import cho_solve

from initializers import posterior
from paired_levels import Plan, common_start, voice_features
from voice import Voice


def transform(raw):
    """Change five coordinates to log contrasts, retaining all 16 inputs.

    The subtracted coordinates are unchanged. Thus this row-wise change of
    basis is invertible before the subsequent training midrank transform.
    The jitter contrast includes a proxy for log fundamental frequency.
    """
    xs, ys = raw
    contrasts = []
    for x in xs:
        if (x.ndim != 2 or x.shape[1] != 16 or not np.isfinite(x).all()
                or np.any(x <= 0)):
            raise ValueError('Expected 16 finite, positive voice measurements')
        z = np.log(x)
        z[:, 1] = z[:, 0]-z[:, 1]  # Jitter(%) / Jitter(Abs)
        z[:, 4] -= z[:, 0]         # Jitter:DDP / Jitter(%)
        z[:, 6] -= z[:, 5]         # Shimmer(dB) / Shimmer
        z[:, 8] -= z[:, 9]         # Shimmer:APQ5 / Shimmer:APQ11
        z[:, 10] -= z[:, 9]        # Shimmer:DDA / Shimmer:APQ11
        contrasts.append(z)
    return contrasts, ys


def acoustic_coordinates(train_x, query_x):
    """Whiten partially, then double the scale on the pitch coordinate."""
    train, query = voice_features(train_x, query_x, True)
    x = np.vstack(train)[:, :-1]
    if x.shape[1] != 16 or any(not np.all(a[:, -1] == 1.) for a in train+query):
        raise ValueError('Append one constant intercept to the 16 voice columns')
    eig, u = np.linalg.eigh(x.T@x/len(x))
    mapping = (u*(np.maximum(eig, 0.)+.01)**(-.125))@u.T
    mapping[:, 1] *= 2.
    mapping /= max(np.std(x@mapping), 1e-10)

    def apply(blocks):
        return [np.column_stack((a[:, :-1]@mapping, a[:, -1])) for a in blocks]

    return apply(train), apply(query)


class VoicePrior(Voice):
    """Partially pool slopes before initializing the same MMTPL objective."""
    def __init__(self, x, y):
        super().__init__(x, y)
        scale = np.maximum([v.std() for v in self.g.ys], 1e-8)
        centered = [v/s for v, s in zip(self.g.ys, scale, strict=True)]
        self.prior = posterior(x, centered, iterations=10, pooled_noise=np.inf)*scale[:, None]
        self.gram = np.stack([z.T@z for z in x])
        self.cross = np.stack([z.T@v for z, v in zip(x, self.g.ys, strict=True)])

    def initialize(self, plan):
        """Blend subject ridge and pooled slopes in centered response units.

        The Plan noise field is the pooled slope fraction. The original
        Gaussian kernel acts only on the training residual at initialization.
        """
        key = plan.strength, plan.noise
        if key not in self.cache:
            if plan.strength <= 0 or not 0 <= plan.noise <= 1:
                raise ValueError('Expected positive ridge and pooling in [0,1]')
            reg = np.eye(self.g.d)*plan.strength
            reg[-1, -1] = 0.
            ridge = np.linalg.solve(self.gram+reg, self.cross[..., None])[..., 0]
            w = ridge + plan.noise*(self.prior-ridge)
            for x, y, slope in zip(self.g.xs, self.g.ys, w, strict=True):
                slope[-1] += .125*np.median(y-x@slope)
            self.cache[key] = w, None
        slope, residual = self.cache[key]
        # A pure task pilot never uses the kernel residual. Keep the
        # already fitted slopes and solve lazily for a subsequent local fit.
        if plan.residual == 0:
            return common_start(self.g, slope, np.zeros_like(self.g.y))
        if residual is None:
            residuals = []
            for x, y, w, chol in zip(self.g.xs, self.g.ys, slope, self.systems, strict=True):
                r = y-x@w
                residuals.append(r-.25*cho_solve(chol, r))
            residual = np.concatenate(residuals)
            self.cache[key] = slope, residual
        return common_start(self.g, slope, plan.residual*residual)


def prepare(train_x, train_y, query_x):
    x, q = acoustic_coordinates(train_x, query_x)
    return VoicePrior(x, train_y), q


def plans():
    """Fourteen different starts, with paired global and local restrictions."""
    for i, ridge in enumerate((32., 48., 64., 96., 128., 192., 256.)):
        for j, blend in enumerate((.375, .625)):
            # Cross the shrinkage path with two empirical Bayes mixtures.
            # Stagger residual fractions to include mild and stronger
            # personalization while keeping the same number of validation fits.
            frac = (.375, .5, .625, .75)[(i+2*j) % 4]
            if frac < .6:
                yield Plan(ridge, blend, frac, 32., 4., .25, .125)
            else:
                yield Plan(ridge, blend, frac, 64., 4., .125, .0625)
