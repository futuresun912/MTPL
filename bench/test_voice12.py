"""Synthetic isolation, v11 parity, projected directions and warm-start replay."""
from unittest.mock import patch

import numpy as np

import tune12
import voice11
import voice12
from fast_models import dot
from repeated import partition
from residual_step import grid


def check(version):
    rng = np.random.default_rng(13)
    seed = 918
    x = [np.exp(rng.normal(size=(n, 16))) for n in (36, 40, 44)]
    y = [np.repeat(rng.normal(size=len(z)//4), 4) for z in x]
    y[0][:28] = 4.
    raw = voice12.voice_prior.transform((x, y))
    xs, ys = partition(*raw, voice12.NAME, 'MMTPL', seed)
    mod = voice12.voice9 if version == 'metric' else voice12.voice_prior
    study, _ = mod.prepare(xs[0], ys[0], xs[1])
    p = next(grid(voice12.NAME))
    cache = {}
    old, new = voice11.models(study, p, {}, version), voice12.models(study, p, cache, version)
    for arm, reference in [('v11', 'full'), ('v11_local', 'local'), ('global', 'global')]:
        np.testing.assert_array_equal(new[arm][0], old[reference][0])
    short = voice12.models(study, p, {}, version, full_only=True)['full']
    np.testing.assert_array_equal(new['full'][0], short[0])
    assert short[1] == new['full'][1] and short[1]['repeated_tasks'] == 1
    assert new['local'][1]['shared'] == 0
    assert new['local'][1]['adjustment'] > 0 or new['local'][1]['final'] == new['local'][1]['alternating']
    g = study.g
    a = rng.normal(size=(g.T, g.d))
    a[0] = 0.
    z = rng.normal(size=(g.T+g.n, g.d))
    d, plateau, deviation, count = voice12.changes(g, a, z, cache)
    assert count == 1 and deviation < 1e-12 and not plateau[g.task != 0].any()
    np.testing.assert_allclose(dot(g.x*a[g.task], d), 0., atol=1e-12)
    weights, _ = voice12.repeated_scores([np.arange(15.), np.ones(12)])
    np.testing.assert_array_equal(weights, [0., 1.])

    ty, hy, hx = ([v.copy() for v in src] for src in (y, y, x))
    split = np.random.default_rng(seed)
    for z, test, held in zip(hx, ty, hy, strict=True):
        idx = split.permutation(len(z))
        test[idx[round(.9*len(z)):]] += 100.
        rest = idx[round(.7*len(z)):]
        held[rest] += 100.
        z[rest] *= 4.
    with patch.object(voice12, 'grid', return_value=list(grid(voice12.NAME))[:2]):
        scores, trace = voice12.run(raw, seed, version)
        other, repeat = voice12.run(mod.transform((x, ty)), seed, version)
        empty, dev = voice12.run(mod.transform((hx, hy)), seed, version, development=True)
    assert not empty and trace == repeat
    for r, t in zip(scores, other, strict=True):
        assert r['trial'] == t['trial'] and r['rmse']+80 < t['rmse']
    for r, t in zip(trace, dev, strict=True):
        assert r == dict(t, validation=r['validation'])


def warm():
    for case in tune12.CASES:
        calls = []

        def fn(p):
            calls.append(p)
            plan = getattr(p, 'plan', p)
            return 1., plan.factor+plan.fusion+plan.l1

        best, log = tune12.select(case, 23, fn)
        assert len(calls) == 20
        for mode in tune12.MODES:
            again, history = tune12.select(case, 23, fn, (mode,))
            assert history == [r for r in log if r['mode'] == mode]
            assert again[mode] == best[mode]


if __name__ == '__main__':
    for version in voice12.VERSIONS:
        check(version)
    warm()
    print('v11 control parity, projection, single-arm fits, isolation and TPE reuse passed.')
