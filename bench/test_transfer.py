"""Small deterministic checks for both transfer directions and selection policies."""
from unittest.mock import patch

import numpy as np

import transfer
from computer10 import rating_step
from fast_models import objective, queries
from residual_step import grid, train
from transfer_step import compare, fit_full, joint_correction, transport


def check(name, version):
    seed = 918
    rng = np.random.default_rng(937)
    if name == 'Computer':
        x = [rng.normal(size=(20, 5))]*6
        y = [rng.normal(size=len(z)) for z in x]
    else:
        x = [np.exp(rng.normal(size=(n, 16))) for n in (36, 40, 44)]
        y = [np.repeat(rng.normal(size=len(z)//4), 4) for z in x]
    mod = transfer.provider(name)
    if version == 'metric':
        import voice9 as mod
    data = mod.transform((x, y)) if name == 'Parkinsons' else (x, y)
    xs, ys = transfer.partition(*data, name, 'MMTPL', seed)
    study, val = mod.prepare(xs[0], ys[0], xs[1])
    g = study.g
    p = next(grid(name))
    old = train(study, p, {})
    paired = compare(study, p, {})
    for label, base in [('v9', 'full'), ('v9_local', 'local_shift'), ('v9_global', 'global')]:
        np.testing.assert_array_equal(paired[label][0], old[base][0])
    only, log = fit_full(study, p, {})
    np.testing.assert_array_equal(only, paired['full'][0])
    assert log == paired['full'][1]
    if name == 'Parkinsons':
        # Broadcasting any one task vector leaves all discrepancies invariant.
        change = rng.normal(size=(g.T, g.d))
        cache = {}
        np.testing.assert_allclose(transport(g, only, cache),
                                   transport(g, only+change[g.task], cache), atol=1e-12)
        a = np.ones_like(change)
        b = np.zeros((g.T+g.n, g.d))
        cfg = p.plan.params()
        bound = objective(g, a, b, cfg)[0]
        last, step, loss = joint_correction(g, cfg, a, b, np.full_like(b, 1e6), bound)
        assert step == 0 and loss == bound
        np.testing.assert_array_equal(last, b)
    else:
        h = np.zeros((g.T, g.d))
        for d in rating_step(g, h, g.y, {}):
            np.testing.assert_array_equal(d, 0.)

    # Perturb test responses, then both held-out folds including features.
    ty, hy, hx = ([v.copy() for v in data] for data in (y, y, x))
    split = np.random.default_rng(seed)
    for z, test, held in zip(hx, ty, hy, strict=True):
        idx = split.permutation(len(z))
        test[idx[round(.9*len(z)):]] += 100.
        rest = idx[round(.7*len(z)):]
        held[rest] += 100.
        z[rest] *= 4.
    with patch.object(transfer, 'grid', return_value=list(grid(name))[:2]):
        args = name, seed, version
        scores, trials = transfer.run((x, y), *args)
        other, trace = transfer.run((x, ty), *args)
        empty, dev = transfer.run((hx, hy), *args, validation_only=True)
    assert not empty and trace == trials
    assert all(r['rmse']+80 < t['rmse'] for r, t in zip(scores, other, strict=True))
    for r, t in zip(trials, dev, strict=True):
        assert r == dict(t, validation=r['validation'])
        assert 0 <= r['final'] <= r['proposal'] <= r['initial']
    assert len(scores) == 2*len(transfer.LABELS)
    for r in scores:
        label = 'full' if r['selection'] == 'at_full' else r['label']
        winner = min((t for t in trials if t['label'] == label), key=lambda t: t['validation'])
        assert winner['trial'] == r['trial']
    if version == 'residual':
        from tune_transfer import select
        pair, history = select(study, val, ys[1], seed)
        for mode in ('grid', 'tpe'):
            winner, theta = pair[mode]
            best = min((r for r in history if r['mode'] == mode), key=lambda r: r['validation'])
            assert winner == best
            assert winner['validation'] == study.score(theta, queries(g, val), ys[1])['rmse']
        _, again = select(study, val, ys[1], seed, ('tpe',))
        assert again == history[14:]


if __name__ == '__main__':
    for data, version in [('Computer', 'residual'), ('Parkinsons', 'residual'),
                          ('Parkinsons', 'metric')]:
        check(data, version)
    print('Shared pilots, full-only equivalence, label isolation, controls and TPE replay passed.')
