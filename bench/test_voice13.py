"""Test sparse voice controls, held-out isolation, decisions and audit rejection."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

import audit_voice13 as audit
import voice12
import voice13
from repeated import partition
from residual_step import grid


def reject(fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except ValueError:
        return
    raise AssertionError('Audit accepted invalid data')


def decisions():
    # A tie must favor the older model regardless of other validation scores.
    costs = dict(full=1., v12=1., local=.5, v12_local=.9)
    assert audit.choose(costs) == ('v12', 'local')
    assert audit.choose(dict(costs, full=.9, local=.9)) == ('full', 'v12_local')
    with TemporaryDirectory() as directory:
        path = Path(directory)/'choices.csv'
        valid = [dict(seed=12, joint='v12', local='local')]
        audit.verify_table(path, valid)
        audit.verify_table(path, valid)
        reject(audit.verify_table, path, [dict(valid[0], joint='full')])


def compression(g, cfg, rng):
    scores = np.array([[1., 0., 1.], [1., 0., 1.]])
    expected = np.array([[True, True, False], [False, True, False]])
    np.testing.assert_array_equal(voice13.smallest(scores, 3), expected)
    assert not voice13.smallest(scores, 0).any()
    assert voice13.smallest(scores, scores.size).all()
    reject(voice13.smallest, scores, scores.size+1)
    reject(voice13.smallest, np.array([np.nan]), 0)

    # A zero bound forces rejection of both sparse proposals. In particular
    # an unsuccessful proposal must not have overwritten the dense model.
    a, b = rng.normal(size=(g.T, g.d)), rng.normal(size=(g.T+g.n, g.d))
    aa, bb = a.copy(), b.copy()
    u, z, loss, limit = voice13.compress(g, a, b, cfg, 'full', 0.)
    assert loss == 0 and limit == 0
    for observed, original in ((a, aa), (b, bb), (u, aa), (z, bb)):
        np.testing.assert_array_equal(observed, original)
    reject(voice13.compress, g, a, b, cfg, 'local', 0.)


def check(version):
    rng, seed = np.random.default_rng(130), 1027
    x = [np.exp(rng.normal(size=(n, 16))) for n in (40, 44, 48)]
    y = [np.repeat(rng.normal(size=len(z)//4), 4) for z in x]
    y[0][:24] = 2.
    mod = voice12.voice9 if version == 'metric' else voice12.voice_prior
    raw = mod.transform((x, y))
    xs, ys = partition(*raw, voice12.NAME, 'MMTPL', seed)
    study, _ = mod.prepare(xs[0], ys[0], xs[1])
    profiles = list(grid(voice12.NAME))[:2]
    compression(study.g, profiles[0].plan.params(), rng)
    dense_cache, sparse_cache = {}, {}
    for p in profiles:
        dense = voice12.models(study, p, dense_cache, version)
        new = voice13.models(study, p, sparse_cache, version)
        for arm, baseline in [('v12', 'full'), ('v12_local', 'local'), ('global', 'global')]:
            np.testing.assert_array_equal(new[arm][0], dense[baseline][0])
        short = voice13.models(study, p, {}, version, full_only=True)['full']
        np.testing.assert_array_equal(short[0], new['full'][0])
        assert short[1] == new['full'][1]
        for part in ('full', 'local'):
            theta, info = new[part]
            assert np.isfinite(theta).all()
            assert info['effective_zeros'] == np.count_nonzero(theta[:, :-1] == 0)
            for k in voice12.LOG:
                assert info[k] == dense[part][1][k]
            if not info['limit']:
                np.testing.assert_array_equal(theta, dense[part][0])
            row = dict(info, n_train=study.g.n, arm=part)
            audit.diagnostic(row, subjects=study.g.T)
            for key, value in [('kept', info['total']+1), ('limit', 1),
                               ('sparse_loss', info['final']+1), ('pruned', -1),
                               ('effective_zeros', info['total']+1), ('sparse_l1', np.nan)]:
                reject(audit.diagnostic, dict(row, **{key: value}), subjects=study.g.T)
            if part == 'local':
                reject(audit.diagnostic, dict(row, sparse_shared=1.), subjects=study.g.T)
    other = next(v for v in voice13.VERSIONS if v != version)
    reject(voice13.models, study, profiles[0], sparse_cache, other)

    # Perturb the test labels only, then both held-out sets' labels and features.
    ty, hy, hx = ([a.copy() for a in source] for source in (y, y, x))
    order = np.random.default_rng(seed)
    for z, test, held in zip(hx, ty, hy, strict=True):
        idx = order.permutation(len(z))
        test[idx[round(.9*len(z)):]] += 100.
        remaining = idx[round(.7*len(z)):]
        held[remaining] += 100.
        z[remaining] *= 3.
    with patch.object(voice13, 'grid', return_value=profiles):
        scores, trace = voice13.run(raw, seed, version)
        changed, same = voice13.run(mod.transform((x, ty)), seed, version)
        empty, dev = voice13.run(mod.transform((hx, hy)), seed, version, development=True)
    assert not empty and trace == same and len(trace) == len(profiles)*len(voice13.ARMS)
    for r, t in zip(trace, dev, strict=True):
        assert r == dict(t, validation=r['validation'])
    for r, t in zip(scores, changed, strict=True):
        assert r['trial'] == t['trial'] and r['rmse']+80 < t['rmse']

    def choices(rows):
        index = {(seed, r['policy'], r['arm']): r for r in rows}
        return audit.adaptive(index, version, seed)[1]
    assert choices(scores) == choices(changed)


if __name__ == '__main__':
    decisions()
    for version in voice13.VERSIONS:
        check(version)
    print('Voice v13 control parity, label isolation, sparse checks and adaptive decisions passed.')
