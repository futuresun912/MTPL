"""Synthetic boundary diagnostic. This is not the PR Table 4 data generator."""
import argparse
import csv
from dataclasses import replace
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score

from fast_models import Graph, Params, fit, parameters, queries
from half_pair import score

GRID = (.01, .03, .1, .3, 1.)
POWERS = (1., .5)
NOISE = (.1, .25, .5)
SIGNALS = ('step', 'smooth')


def samples(seed, kind, noise):
    """Three outputs on a shared design. The regions are hidden from fitting."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(-1., 1., (500, 2))
    x[:, 1] *= .5
    region = np.digitize(x[:, 0], [-1/3, 1/3])
    if kind not in SIGNALS:
        raise ValueError(kind)
    signal = region-1 if kind == 'step' else np.sqrt(2.)*x[:, 0]
    y = signal[:, None]*[1., -.8, 1.2] + noise*rng.normal(size=(len(x), 3))
    return np.column_stack([x, np.ones(len(x))]), y, region if kind == 'step' else None


def select(x, y):
    """Use the first 100 rows for fitting and the next 200 for validation."""
    g = Graph([x[:100]]*3, list(y[:100].T), 'MMTPL')
    p = Params(1., 0., 1., .05, .1, .001, outer=12, inner=2, smooth=.02)
    a = np.ones((g.T, g.d))
    f = np.zeros((g.n+g.T, g.d))
    f[g.T:, -1] = g.y
    d = g.dist(f)
    half = g.with_power(.5)
    size = half.fusion_norm(d)
    scale = g.fusion_norm(d)/size if size > 0 else 1/(2*len(d))
    q = queries(g, [x[100:]]*g.T)
    trials, models = [], []
    for strength in GRID:
        for graph, ratio in ((g, 1.), (half, scale)):
            cfg = replace(p, fusion=strength*ratio)
            theta, h = fit(graph, cfg, initial_pair=(a, f))
            if not np.isfinite(h).all() or np.any(np.diff(h) > 0):
                raise ArithmeticError('Expected finite monotone descent')
            val = score(theta, q, np.zeros(3), list(y[100:].T))
            trials.append(dict(p=graph.p, strength=strength, fusion=cfg.fusion,
                               initial=h[0], final=h[-1], steps=len(h)-1, val_rmse=val))
            models.append(theta)
        np.testing.assert_allclose(trials[-1]['initial'], trials[-2]['initial'], rtol=1e-10)
    losses = np.array([r['val_rmse'] for r in trials]).reshape(-1, 2)
    winners = 2*losses.argmin(0)+np.arange(2)
    return g, parameters(g, a, f), models, trials, winners


def run(x, y, region):
    g, base, models, trials, winners = select(x[:300], y[:300])
    q = queries(g, [x[300:]]*g.T)

    def error(theta):
        return score(theta, q, np.zeros(3), list(y[300:].T))

    # Only now use any hidden labels. Evaluate on local training edges.
    ids = g.i >= g.T
    i, j = g.i[ids]-g.T, g.j[ids]-g.T
    rows = []
    if region is not None:
        labels = np.tile(region[:100], g.T)
        boundary = labels[i] != labels[j]
        if not boundary.any() or boundary.all():
            raise ValueError('Need both same-region and cross-region edges')

        def lengths(theta):
            return np.linalg.norm(theta[i]-theta[j], axis=1)

        initial = lengths(base)
        ap0 = average_precision_score(boundary, initial)
    else:
        ap0 = None
    raw_rmse = error(base)
    for idx, (trial, model) in enumerate(zip(trials, models, strict=True)):
        stats = dict(ap=None, boundary_rate=None, within_ratio=None, between_ratio=None)
        if region is not None:
            final = lengths(model)
            stats.update(ap=average_precision_score(boundary, final),
                         boundary_rate=boundary.mean(),
                         within_ratio=final[~boundary].sum()/initial[~boundary].sum(),
                         between_ratio=final[boundary].sum()/initial[boundary].sum())
        selected = idx in winners
        rows.append(dict(**trial, selected=int(selected), **stats, start_ap=ap0,
                         start_rmse=raw_rmse, test_rmse=error(model) if selected else None))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=Path('results/power/synthetic.csv'))
    parser.add_argument('--seed', type=int, default=220270)
    parser.add_argument('--repeats', type=int, default=20)
    args = parser.parse_args()
    if args.repeats < 1 or args.seed < 0:
        parser.error('Require a positive repeat count and nonnegative seed')
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open('x', newline='') as out:
        writer = None
        for seed in range(args.seed, args.seed+args.repeats):
            for kind in SIGNALS:
                for noise in NOISE:
                    rows = [dict(seed=seed, kind=kind, noise=noise, **r)
                            for r in run(*samples(seed, kind, noise))]
                    if writer is None:
                        writer = csv.DictWriter(out, fieldnames=rows[0])
                        writer.writeheader()
                    writer.writerows(rows)
            out.flush()
            print('Finished synthetic seed', seed, flush=True)


if __name__ == '__main__':
    main()
