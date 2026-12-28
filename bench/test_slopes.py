"""Offline local-field, replay and information-isolation tests."""
import numpy as np
from audit_slopes import verify
from controlled import provider
from fast_models import dot, parameters
from repeated import partition
from slope_search import NAMES, initial, profiles, run


def check_study(name):
    seed = 313
    rng = np.random.default_rng(741)
    x = ([rng.normal(size=(30, 5))]*4 if name == 'Computer'
         else [np.exp(rng.normal(size=(n, 16))) for n in (30, 40, 50)])
    y = [rng.normal(size=len(v)) for v in x]
    mod = provider(name)
    data = mod.transform((x, y)) if name == 'Parkinsons' else (x, y)
    xs, ys = partition(*data, name, 'MMTPL', seed)
    study, _ = mod.prepare(xs[0], ys[0], xs[1])
    g = study.g
    p = next(profiles(name))
    a, b = study.initialize(p.plan)
    pair = initial(study, p, {})
    np.testing.assert_array_equal(pair[0], a)
    np.testing.assert_array_equal(pair[1][:g.T], b[:g.T])
    before, after = parameters(g, a, b), parameters(g, *pair)
    assert not np.allclose(before, after)
    if name == 'Parkinsons':
        np.testing.assert_allclose(dot(g.x, before), dot(g.x, after), atol=1e-13)
    # Perturb both held-out inputs and labels in the development run.
    changed = [v.copy() for v in y]
    broken = [v.copy() for v in x]
    perm = np.random.default_rng(seed)
    for xx, yy in zip(broken, changed, strict=True):
        held = perm.permutation(len(xx))[round(.9*len(xx)):]
        yy[held] += 100.
        xx[held] *= 10.
    scores, trace = run((x, y), name, seed, step_study=True)
    assert run((broken, changed), name, seed, True, True) == ([], trace)
    other, log = run((x, changed), name, seed, step_study=True)
    assert log == trace
    assert all(u['trial'] == v['trial'] and u['rmse']+90 < v['rmse']
               for u, v in zip(scores, other, strict=True))
    sizes = (*[sum(map(len, v)) for v in ys], g.T)
    if name == 'Computer':
        distinct, log = run((x, y), name, seed, distinct=True)
        verify(distinct, log, name, [seed], sizes, distinct=True)
        assert run((broken, changed), name, seed, True, distinct=True) == ([], log)
    args = name, [seed], sizes, True
    verify(scores, trace, *args)
    with np.testing.assert_raises(ValueError):
        verify([dict(r, trial=-1) for r in scores], trace, *args)
    with np.testing.assert_raises(ValueError):
        verify(scores, trace[:-1], *args)
    bad = trace.copy()
    bad[-1] = dict(bad[-1], fusion=0.)
    with np.testing.assert_raises(ValueError):
        verify(scores, bad, *args)


if __name__ == '__main__':
    for name in NAMES:
        check_study(name)
    print('Slope invariants, TPE replay, held-out isolation and corrupted-log tests passed.')
