"""Offline tests of factor scaling, damping and paired MMTPL selection."""
from dataclasses import replace
from unittest.mock import patch

import numpy as np

import joint_levels as joint
from balance_check import balance
from fast_models import Graph, Params, fit, objective, parameters, start
from paired_levels import common_start


def sample():
    rng = np.random.default_rng(5112)
    x = [np.column_stack((rng.normal(size=(n, 5)), np.ones(n))) for n in (11, 15, 13)]
    y = [rng.normal(size=len(a)) for a in x]
    cfg = Params(1., .2, .5, .5, .2, .02, rank=3, outer=1, inner=2)
    return x, y, cfg


def test_balance():
    x, y, cfg = sample()
    g = Graph(x, y, 'MMTPL')
    rng = np.random.default_rng(1313)
    pair = common_start(g, rng.normal(size=(g.T, g.d)), rng.normal(size=g.n))
    original = [v.copy() for v in pair]
    for part in ('full', 'local', 'global'):
        reference = parameters(g, *pair)
        if part == 'global':
            reference = (pair[0]*pair[1][:g.T])[g.task]
        for rule in ('column', 'intercept', 'scalar'):
            a, b = joint.prepare_pair(g, cfg, pair, part, rule)
            np.testing.assert_allclose(parameters(g, a, b), reference, atol=1e-13)
            if part == 'local':
                assert not b[:g.T].any()
            if part == 'global':
                assert not b[g.T:].any()
        a, b = joint.column_balance(g, cfg, pair, part)
        scalar, _ = balance(g, cfg, pair, part)
        cost = objective(g, a, b, cfg)[0]
        assert cost <= objective(g, *scalar, cfg)[0]+1e-12
        # At the per-column optimum, the two scaling costs agree.
        right = cfg.l1*np.abs(b).sum(0)
        right[-1] += cfg.fusion*g.fusion_norm(g.dist(b))
        np.testing.assert_allclose(cfg.factor*np.linalg.norm(a, axis=0), right)
        for v, copy in zip(pair, original, strict=True):
            np.testing.assert_array_equal(v, copy)
    for i in (1, g.T):
        bad = pair[1].copy()
        bad[i, 0] += .1
        with np.testing.assert_raises(ValueError):
            joint.column_balance(g, cfg, (pair[0], bad), 'full')
    with np.testing.assert_raises(ValueError):
        joint.column_balance(g.with_power(.5), cfg, pair, 'full')
    with np.testing.assert_raises(ValueError):
        joint.prepare_pair(g, cfg, pair, 'full', 'unknown')


def test_damping():
    x, y, cfg = sample()
    for method in ('MTPL', 'MMTPL'):
        g = Graph(x, y, method)
        pair = start(g, cfg)
        original = [v.copy() for v in pair]
        for invalid in (0., -.01, 1.01, np.nan):
            with np.testing.assert_raises(ValueError):
                fit(g, cfg, local_fraction=invalid)
        info = {}
        theta, h = fit(g, cfg, initial_pair=pair, rate=.25, diagnostics=info)
        assert 'pair' not in info
        updated = []
        for fraction in (1., .125):
            diag = {}
            coef, curve = fit(g, cfg, initial_pair=pair, rate=.25, local_fraction=fraction,
                              diagnostics=diag, keep_factors=True)
            if fraction == 1.:
                np.testing.assert_array_equal(theta, coef)
                np.testing.assert_array_equal(h, curve)
            assert len(curve) == 2 and curve[1] < curve[0]
            a, b = diag['pair']
            updated.append(b)
            np.testing.assert_allclose(coef, parameters(g, a, b))
            np.testing.assert_allclose(curve[-1], objective(g, a, b, cfg)[0])
        full, damped = updated
        assert np.linalg.norm(full[g.T:]-pair[1][g.T:]) > 0
        np.testing.assert_array_equal(damped[:g.T], full[:g.T])
        np.testing.assert_allclose(damped[g.T:]-pair[1][g.T:],
                                   .125*(full[g.T:]-pair[1][g.T:]), atol=1e-14)
        details = {}
        p = replace(cfg, outer=3)
        coef, curve = fit(g, p, initial_pair=pair, warm_steps=2, local_fraction=.25,
                          diagnostics=details, keep_factors=True, keep_distances=True)
        assert np.all(np.diff(curve) <= 0.)
        a, b = details['pair']
        np.testing.assert_allclose(coef, parameters(g, a, b))
        np.testing.assert_allclose(curve[-1], objective(g, a, b, p)[0])
        np.testing.assert_allclose(details['edge_distances'], g.dist(b))
        for v, copy in zip(pair, original, strict=True):
            np.testing.assert_array_equal(v, copy)


def check_study(name, mapped=False):
    rng = np.random.default_rng(731)
    if name == 'WQ':
        x = [rng.integers(0, 4, size=(30, 14)).astype(float)]*3
    elif name == 'Computer':
        x = [rng.normal(size=(20, 5))]*3
    else:
        x = [np.exp(rng.normal(size=(n, 16))) for n in (20, 30)]
    y = [rng.normal(size=len(v)) for v in x]
    changed = [v.copy() for v in y]
    seed = 701
    rng = np.random.default_rng(seed)
    for i, v in enumerate(changed):
        if not i or name != 'WQ':
            test = rng.permutation(len(v))[round(.9*len(v)):]
        v[test] += 100.
    winners = []
    select, evaluate = joint.select, joint.evaluate
    options = list(joint.grid(name))
    assert len(options) == 14
    # Exercise all 14 trials on Computer. A compact subset suffices for
    # the other transformations and includes the ends of each grid.
    if name != 'Computer' or mapped:
        options = [options[i] for i in (0, 1, 8, 13)]

    def capture(study, q, val, dataset):
        if dataset == 'WQ':
            assert all(v is study.g.xs[0] for v in study.g.xs)
        choices, trace = select(study, q, val, dataset)
        winners.append(choices)
        return choices, trace

    def check_frozen(study, q, target, picked):
        rows = evaluate(study, q, target, picked)
        _, theta, shared = picked['full']
        task = shared[study.g.task]
        for label, component in [('frozen_global', task), ('frozen_local', theta-task)]:
            row = next(r for r in rows if r['label'] == label)
            values = study.score(component, q, target)
            assert all(row[k] == v for k, v in values.items())
        return rows

    with (patch.object(joint, 'select', capture),
          patch.object(joint, 'evaluate', check_frozen),
          patch.object(joint, 'grid', lambda _: iter(options))):
        rows, trace = joint.run((x, y), name, seed, mapped)
        other, replay = joint.run((x, changed), name, seed, mapped)
        if name == 'WQ':
            dry, log = joint.run((x, changed), name, seed, validation_only=True)
            assert not dry and log == trace
            with np.testing.assert_raises(ValueError):
                joint.run((x, y), name, seed, mapped=True)
    assert trace == replay
    for t in trace:
        assert 'rmse' not in t
        loss = t['val_rmse']
        if name == 'WQ':
            loss += .7*t['val_mae']+.25*t['train_scale']*t['val_nmse']
        assert np.isclose(loss, t['validation'])
    selected = {}
    for part in joint.parts(name):
        group = [t for t in trace if t['part'] == part]
        assert [t['trial'] for t in group] == list(range(len(options)))
        selected[part] = min(group, key=lambda t: t['validation'])
    for label, (arm, source) in joint.BORROW.items():
        selected[label] = next(t for t in trace if t['part'] == arm and
                               t['trial'] == selected[source]['trial'])
    left, right = winners[:2]
    assert set(left) == set(right) == set(selected)
    for label in left:
        for a, b in zip(left[label][1:], right[label][1:], strict=True):
            if a is None:
                assert b is None
            else:
                np.testing.assert_array_equal(a, b)
    selected.update(frozen_global=selected['full'], frozen_local=selected['full'])
    assert {r['label'] for r in rows} == set(selected)
    for a, b in zip(rows, other, strict=True):
        assert all(a[k] == v for k, v in selected[a['label']].items())
        assert all(a[k] == b[k] for k in a if k not in ('rmse', 'mae', 'nmse'))
        assert b['rmse'] > a['rmse']+90
        if a['part'] == 'global':
            assert a['local_rms'] == 0.


def test_studies():
    for name in joint.NAMES:
        check_study(name)
    check_study('Computer', mapped=True)


if __name__ == '__main__':
    test_balance()
    test_damping()
    test_studies()
    print('Column balance, local damping, frozen factors, crossed choices and label isolation passed.')
