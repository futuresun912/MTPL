"""Small offline checks for the residual update and its paired controls."""
from dataclasses import replace
from unittest.mock import patch

import numpy as np

import residual_study as study
from fast_models import parameters
from residual_step import LABELS, accept, fold, grid, pooled_field, voice_direction


def directions(g, name):
    # Both safeguards must remain finite when a feature or intercept vanishes.
    cfg = next(grid(name)).plan.params()
    with np.errstate(divide='raise', invalid='raise', over='raise'):
        for tiny in (0., 1e-14, -1e-14):
            h = np.full_like(g.x, tiny)
            if name == 'Computer':
                field = pooled_field(g, g.y, h, {})
            else:
                field, gains = voice_direction(g, g.y, h, {}, .5)
                np.testing.assert_array_equal(field[:, -1], 0.)
                assert np.all((gains >= .25) & (gains <= .75))
                _, flat = voice_direction(g, np.zeros(g.n), h, {}, .5)
                np.testing.assert_array_equal(flat, .25)
            assert np.isfinite(field).all()

    # A deliberately oversized intercept step must backtrack twice.
    cfg = replace(cfg, factor=0., fusion=0., l1=0.)
    a = np.ones((g.T, g.d))
    b = np.zeros((g.T+g.n, g.d))
    delta = np.zeros_like(b)
    delta[g.T:, -1] = 5*g.y
    v, step, old, new = accept(g, cfg, a, b, delta)
    assert step == .25 and new < old
    np.testing.assert_allclose(new, old/16)
    v, step, old, new = accept(g, cfg, a, b, -delta)
    assert step == 0 and old == new
    np.testing.assert_array_equal(v, b)
    b[:g.T] = 1.
    np.testing.assert_array_equal(parameters(g, a, fold(g, b)), parameters(g, a, b))


def check(name, version):
    seed = 912
    rng = np.random.default_rng(764)
    if name == 'Computer':
        x = [rng.normal(size=(30, 5))]*5
        y = [rng.normal(size=len(z)) for z in x]
    else:
        x = [np.exp(rng.normal(size=(n, 16))) for n in (36, 40, 44)]
        y = [np.repeat(rng.normal(size=len(z)//4), 4) for z in x]
    mod = study.provider(name)
    data = mod.transform((x, y)) if name == 'Parkinsons' else (x, y)
    if version == 'residual':
        xs, ys = study.partition(*data, name, 'MMTPL', seed)
        directions(mod.prepare(xs[0], ys[0], xs[1])[0].g, name)

    # Change only the test labels, then both held-out folds. Neither can
    # affect the fitted candidates. Validation can affect their selection.
    test_y = [v.copy() for v in y]
    held_y = [v.copy() for v in y]
    held_x = [v.copy() for v in x]
    split = np.random.default_rng(seed)
    for z, test, held in zip(held_x, test_y, held_y, strict=True):
        idx = split.permutation(len(z))
        test[idx[round(.9*len(z)):]] += 100.
        other = idx[round(.7*len(z)):]
        held[other] += 100.
        z[other] *= 4.
    options = study.candidates(name, version)[:2]
    with patch.object(study, 'candidates', return_value=options):
        args = name, seed, version
        scores, trace = study.run((x, y), *args)
        other, rerun = study.run((x, test_y), *args)
        empty, perturbed = study.run((held_x, held_y), *args, validation_only=True)
    assert not empty and rerun == trace
    assert all(r['rmse']+80 < t['rmse'] for r, t in zip(scores, other, strict=True))
    arms = ('start', *study.ARMS) if version == 'v8' else LABELS
    assert {r['label'] for r in scores} == set(arms)
    for r, t in zip(trace, perturbed, strict=True):
        assert r['validation'] != t['validation']
        assert r == dict(t, validation=r['validation'])
        if r['label'] == 'start':
            continue
        keys = ('initial', 'final') if version == 'v8' else ('initial', 'proposal', 'fitted', 'final')
        loss = [r[k] for k in keys]
        assert np.isfinite(loss).all() and np.all(np.diff(loss) <= 0)
        if r['label'] == 'global':
            assert r['local_rms'] == 0.


if __name__ == '__main__':
    for dataset in ('Computer', 'Parkinsons'):
        for variant in ('v8', 'residual'):
            check(dataset, variant)
    check('Parkinsons', 'metric')
    print('Residual directions, monotone steps, paired controls and held-out isolation passed.')
