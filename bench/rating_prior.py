"""Training-only student and design uncertainty for repeated rating profiles."""
import numpy as np

from computer5 import ComputerStudy
from fast_models import dot
from paired_levels import Plan, common_start


def reliability(index, count, error, noise):
    """Pool squared standardized errors for training rows with the same design.

    The 30 pseudo-observations have unit standardized variance. The exponent
    reduces the effect of differences in small-sample reliability.
    """
    standardized = error/noise[:, None]
    sums = np.bincount(index, weights=standardized.ravel(), minlength=len(count))
    return (((sums+30)/(count+30))**.75)[index].reshape(error.shape)


def _prepare(xs, ys):
    """Cache training-only design statistics for a single rating study."""
    x, ratings = np.stack(xs), np.stack(ys)
    t, n, d = x.shape
    if (not min(t, n, d) or ratings.shape != (t, n) or
            not np.isfinite(x).all() or not np.isfinite(ratings).all() or
            not np.all(x[:, :, -1] == 1)):
        raise ValueError('Invalid ratings or intercept')
    _, index, count = np.unique(x.reshape(-1, d), axis=0, return_inverse=True,
                                return_counts=True)
    return x, ratings, index.ravel(), count, ratings.mean(), ratings.var(axis=1), x.transpose(0, 2, 1)@x


def rating_slopes(xs, ys, strength, noise_count, iterations=20):
    """Posterior student slopes with a shared design-specific noise modifier.

    Reweight only the initial estimates. MMTPL still fits the original
    squared-error loss. Neither held-out inputs nor responses enter this step.
    """
    return _slopes(_prepare(xs, ys), strength, noise_count, iterations)


def _slopes(prepared, strength, noise_count, iterations=20, *, inverse=np.linalg.inv):
    if (not np.isfinite([strength, noise_count]).all() or iterations < 1 or
            strength < 0 or noise_count < 0):
        raise ValueError('Invalid prior settings')
    x, ratings, index, count, center, spread, gram = prepared
    t, n, d = x.shape
    scale = np.maximum(np.sqrt((spread+strength*spread.mean())/(1+strength)), .25)
    y = (ratings-center)/scale[:, None]
    cross = np.einsum('tni,tn->ti', x, y)
    eye = np.eye(d)
    mean = np.linalg.solve(gram.sum(0)+.001*eye, cross.sum(0))
    variance = max(1e-8, np.mean((y-x@mean)**2))
    noise = np.full(t, variance)
    cov = eye*variance/d
    for step in range(iterations):
        precision = np.linalg.inv(cov+1e-8*eye)
        c = inverse(precision+gram/noise[:, None, None])
        w = np.einsum('tij,tj->ti', c, cross/noise[:, None]+precision@mean)
        mean = w.mean(0)
        # Only the posterior means enter the returned slopes. The covariance,
        # residual weights and noise below prepare the next iteration.
        if step + 1 == iterations:
            break
        cov = c.mean(0) + (w-mean).T@(w-mean)/t
        cov = .75*cov + .25*np.diag(cov.diagonal())
        residual = y - np.einsum('tni,ti->tn', x, w)
        err = residual**2 + np.einsum('tni,tni->tn', x@c, x)
        if step >= 5:
            h = reliability(index, count, err, noise)
            # Student-t precision with eight degrees of freedom, relative
            # to task variance. Divide by the design-specific multiplier.
            weights = 9/(8*h+err/noise[:, None])
            gram = (x*weights[:, :, None]).transpose(0, 2, 1)@x
            cross = np.einsum('tni,tn->ti', x, y*weights)
            err *= weights
        noise = np.maximum((err.sum(1)+noise_count*err.mean())/(n+noise_count), 1e-8)
    # In units of pooled rating spread, attenuate weakly varying slopes
    # and allow up to 10% extra variation for strongly heterogeneous ones.
    # Restore half of the remaining mean residual in the intercept.
    slopes = w[:, :-1]
    variation = slopes.var(0)
    multiplier = .65 + .45*variation/(.08**2+variation)
    slopes[:] = mean[:-1] + (slopes-mean[:-1])*multiplier
    w[:, -1] += .5*(y - np.einsum('tni,ti->tn', x, w)).mean(1)
    w *= scale[:, None]
    w[:, -1] += center
    return w


class RatingStudy(ComputerStudy):
    def initialize(self, plan):
        key = plan.strength, plan.noise
        g = self.g
        if key not in self.cache:
            if not hasattr(self, '_stats'):
                self._stats = _prepare(g.xs, self.y)
            w = _slopes(self._stats, *key, inverse=getattr(self, 'posterior_inverse', np.linalg.inv))
            w[:, -1] -= self.mu
            self.cache[key] = w, g.y-dot(g.x, w[g.task])
        w, residual = self.cache[key]
        return common_start(g, w, plan.residual*residual)

    def model(self, plan, part):
        theta, info = super().model(plan, part)
        info['spread_pool'] = plan.strength
        return theta, info


def prepare(train_x, train_y, query_x):
    return RatingStudy(train_x, train_y), query_x


def plans():
    """Four cached posterior fits, with distinct nonzero residual starts.

    Each row gives a residual fraction and a matched set of factor penalty,
    fusion penalty, l1 penalty, and step rate. The first two priors also get
    a fourth start, yielding fourteen candidates per validation arm.
    """
    settings = [(.01, .5, 2., .25, .35), (.025, .125, 4., .03125, .7),
                (.05, .5, 4., .125, .5), (.1, .25, 2., .0625, .35)]
    priors = [(.5, 2.), (.25, 1.), (.25, 2.), (.5, 1.)]
    return [Plan(*prior, *setting) for i, prior in enumerate(priors)
            for setting in settings[:4 if i < 2 else 3]]


def design_coordinates(train_x, train_y, query_x):
    """Optional supervised map for repeated designs, estimated on training rows.

    Project the mean residual per design off the linear feature space. Move
    that design along the mean slope to restore half of the orthogonal
    component. An unseen design gets only training-based feature rescaling.
    """
    w = rating_slopes(train_x, train_y, .5, 2.)
    x = np.stack(train_x)
    n_features = x.shape[-1]-1
    if n_features < 1:
        raise ValueError('Expected rating attributes before the intercept')
    attributes = x[:, :, :-1].reshape(-1, n_features)
    designs, idx, counts = np.unique(attributes, axis=0, return_inverse=True,
                                    return_counts=True)
    residual = np.stack(train_y)-np.einsum('tnd,td->tn', x, w)
    pooled = np.bincount(idx.ravel(), weights=residual.ravel())/counts
    matrix = np.column_stack((designs, np.ones(len(designs))))
    unexplained = pooled - matrix@np.linalg.lstsq(matrix, pooled, rcond=None)[0]
    direction = w[:, :-1].mean(0)
    norm2 = np.linalg.norm(direction)**2
    shift = .5*unexplained[:, None]*direction/norm2 if norm2 > 1e-10 else np.zeros_like(designs)
    lookup = dict(zip(map(tuple, designs), shift, strict=True))
    scale = (.005+np.mean(w[:, :-1]**2, axis=0))**.125
    scale /= np.sqrt(np.mean(scale**2))

    def apply(blocks):
        rows = np.vstack(blocks)
        default = np.zeros_like(direction)
        delta = np.stack([lookup.get(tuple(v), default) for v in rows[:, :-1]])
        rows[:, :-1] = (rows[:, :-1]+delta)*scale
        return np.split(rows, np.cumsum(list(map(len, blocks)))[:-1])

    return apply(train_x), apply(query_x)
