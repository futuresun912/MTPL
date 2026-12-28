"""Joint correction for repeated training designs in Computer."""
import numpy as np
from residual_step import designs


def rating_field(g, residual, cache):
    """Predict residuals at observed training designs across all students."""
    z, ids, counts, _ = designs(g, cache)
    # Estimate design effects on a common scale, shrinking student variances.
    n = np.bincount(g.task)
    var = (g.R.T@(g.y*g.y))/n
    scale = np.sqrt(.5*(var+var.mean())+1e-8)
    r = residual/scale[g.task]
    center = np.bincount(ids, weights=r)/counts
    # Students with similar observed residuals can have similar departures
    # from the design means. Missing residuals contribute zero after centering.
    nc = len(z)
    surprise = r-center[ids]
    table = np.zeros((g.T, nc))
    np.add.at(table, (g.task, ids), surprise)
    x = table/(table.std(axis=0)+.01)
    # Each ridge system involves only students who rated the design.
    if 'groups' not in cache:
        cache['groups'] = [np.flatnonzero(ids == j) for j in range(nc)]
    gram, rhs = [], []
    for rows in cache['groups']:
        obs = x[g.task[rows]]
        gram.append(obs.T@obs)
        rhs.append(obs.T@surprise[rows])
    beta = np.linalg.solve(np.stack(gram)+300.*np.eye(nc), np.stack(rhs)[..., None])[..., 0]
    # Remove the direct self-response term in each fitted update.
    np.fill_diagonal(beta, 0.)
    return (center+x@beta.T)*scale[:, None]


def rating_step(g, a, residual, cache):
    """Return task and local loading directions from the same residual table."""
    field = rating_field(g, residual, cache)
    h = a[g.task]
    z, ids, _, weights = cache['designs']
    # Send the linear projection to the shared node, then fit the orthogonal
    # residuals on the same training design neighborhoods as pooled_field.
    slope = np.linalg.lstsq(z, field.T, rcond=None)[0].T
    correction = weights@(field-slope@z.T).T
    local = correction.transpose(2, 0, 1)[g.task, ids]
    return slope*a/(a*a+.001), local*h/(h*h+.001)
