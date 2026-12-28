"""Regression tests for paired refinement, folding and data isolation."""
from unittest.mock import patch

import numpy as np

import voice11 as algo
from fast_models import combine, objective
from residual_step import REDUCTION, fold, grid, pilot_fit
from transfer_step import compare


def check(version):
    random = np.random.default_rng(937)
    x = [np.exp(random.normal(size=(n, 16))) for n in (36, 40, 44)]
    y = [np.repeat(random.normal(size=len(z)//4), 4) for z in x]
    seed = 918
    data = algo.voice_prior.transform((x, y))
    xs, ys = algo.partition(*data, algo.NAME, 'MMTPL', seed)
    mod = algo.voice9 if version == 'metric' else algo.voice_prior
    study, _ = mod.prepare(xs[0], ys[0], xs[1])
    g = study.g
    p = next(grid(algo.NAME))
    _, a, b, _, cfg = pilot_fit(study, p)
    assert cfg.l1 == p.plan.l1/REDUCTION
    b += random.normal(size=b.shape)
    same = fold(g, b)
    center = algo.consensus(g, b)
    np.testing.assert_allclose(combine(g, b), combine(g, center), atol=1e-14)
    assert np.abs(center).sum() <= np.abs(same).sum()
    np.testing.assert_allclose(objective(g, a, same, cfg)[0]-objective(g, a, center, cfg)[0],
                               cfg.l1*(np.abs(same).sum()-np.abs(center).sum()), atol=1e-9)
    old = compare(study, p, {})
    paired = algo.models(study, p, {}, version)
    for arm, label in [('v10', 'full'), ('v10_local', 'local_fold'), ('global', 'global')]:
        np.testing.assert_array_equal(paired[arm][0], old[label][0])
    single = algo.models(study, p, {}, version, full_only=True)
    np.testing.assert_array_equal(paired['full'][0], single['full'][0])
    assert paired['full'][1] == single['full'][1]
    ty, hy, hx = ([v.copy() for v in src] for src in (y, y, x))
    split = np.random.default_rng(seed)
    for z, test, held in zip(hx, ty, hy, strict=True):
        idx = split.permutation(len(z))
        test[idx[round(.9*len(z)):]] += 100.
        rest = idx[round(.7*len(z)):]
        held[rest] += 100.
        z[rest] *= 4.
    with patch.object(algo, 'grid', return_value=list(grid(algo.NAME))[:2]):
        scores, trials = algo.run(data, seed, version)
        other, trace = algo.run(mod.transform((x, ty)), seed, version)
        empty, dev = algo.run(mod.transform((hx, hy)), seed, version, development=True)
    assert not empty and trace == trials and len(scores) == len(algo.ARMS)*2
    for r, t in zip(scores, other, strict=True):
        assert r['trial'] == t['trial'] and r['rmse']+80 < t['rmse']
    for r, t in zip(trials, dev, strict=True):
        assert r == dict(t, validation=r['validation'])


if __name__ == '__main__':
    for version in algo.VERSIONS:
        check(version)
    print('Folding, isolation, v10 controls and selected-only fits passed.')
