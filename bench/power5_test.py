"""Offline checks of power selection, control integrity and hidden-label isolation."""
import numpy as np

from audit_half import check
from power5 import run
from power5_audit import check_control
import power5_synthetic as toy


def real_protocol():
    rng = np.random.default_rng(127)
    x = rng.normal(size=(440, 4))
    y = rng.normal(size=(440, 3))
    seed = 1551
    changed = y.copy()
    changed[np.random.default_rng(seed).permutation(len(y))[:200]] += 200.
    for name in ('SARCOS', 'RF1'):
        results, trials = run(x, y, name, seed, 40)
        check(trials, results)
        check_control(trials, results)
        other, trace = run(x, changed, name, seed, 40)
        for row, alternate in zip(trials, trace, strict=True):
            assert all(row[k] == alternate[k] for k in row if k != 'fit_s')
        for row, alternate in zip(results, other, strict=True):
            assert row['trial'] == alternate['trial']
            assert row['selected_start'] == alternate['selected_start']
            for k in ('start_rmse', 'selected_start_rmse', 'test_rmse'):
                assert alternate[k] > row[k]+150
        wrong = [dict(r, selected_start=1-r['selected_start']) for r in results]
        try:
            check_control(trials, wrong)
        except ValueError:
            pass
        else:
            raise AssertionError('Audit accepted a wrong start-only control')


def toy_protocol():
    x, y, regions = toy.samples(726, 'step', .25)
    result = toy.run(x, y, regions)
    other = toy.run(x, y, np.random.default_rng(53).permutation(regions))
    y[300:] -= 200
    changed = toy.run(x, y, regions)
    assert len(result) == 2*len(toy.GRID)
    assert sum(r['selected'] for r in result) == 2
    assert any(r['ap'] != s['ap'] for r, s in zip(result, other, strict=True))
    for r, s, t in zip(result, other, changed, strict=True):
        for k in ('initial', 'final', 'steps', 'val_rmse', 'selected'):
            assert r[k] == s[k] == t[k]
        assert r['test_rmse'] == s['test_rmse']
        assert r['ap'] == t['ap']
        if r['selected']:
            assert t['test_rmse'] > r['test_rmse']+150
        else:
            assert r['test_rmse'] is None and t['test_rmse'] is None
    x, y, none = toy.samples(726, 'smooth', .25)
    assert none is None
    assert all(r['ap'] is None for r in toy.run(x, y, none))


if __name__ == '__main__':
    real_protocol()
    toy_protocol()
    print('Paired power fits, raw controls, hidden regions and held-out labels passed.')
