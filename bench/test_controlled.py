"""Offline checks for matched starts, selection and test-response isolation."""
from dataclasses import asdict
from types import SimpleNamespace

import numpy as np

from controlled import FIELDS, arms, candidates, lift, run, select
from fast_models import Graph, parameters


def test_lift():
    rng = np.random.default_rng(121)
    for lengths in ((8, 8), (8, 10)):
        x = [np.column_stack((rng.normal(size=(n, 4)), np.ones(n))) for n in lengths]
        y = [rng.normal(size=n) for n in lengths]
        source, dest = (Graph(x, y, m) for m in ('MMTPL', 'MTPL'))
        a = rng.normal(size=(source.T, source.d))
        b = rng.normal(size=(source.T+source.n, source.d))
        b[source.T:, :-1] = 0
        expected = parameters(source, a, b)
        converted = parameters(dest, *lift(dest, (a, b)))
        np.testing.assert_allclose(converted, expected, atol=1e-14)
        b[source.T, 0] = 1
        with np.testing.assert_raises(ValueError):
            lift(dest, (a, b))


def test_ties():
    # Place tied minima at different trials for the raw and fitted arms.
    plans = candidates('Computer', 'MMTPL')[:3]

    def evaluate(plan, part, target):
        losses = (2., 1., 1.) if part == 'full' else (1., 1., 2.)
        return {'rmse': losses[plans.index(plan)]}, {}

    fold = SimpleNamespace(g=SimpleNamespace(method='MMTPL'), evaluate=evaluate)
    chosen, _ = select(fold, None, plans, 901)
    for label, part, i in [('full', 'full', 1), ('start', 'start', 0),
                           ('start_at_full', 'start', 1), ('full_at_start', 'full', 0)]:
        row, plan = chosen[label]
        assert (row['part'], row['trial'], plan) == (part, i, plans[i])


def synthetic(name):
    rng = np.random.default_rng(820)
    if name == 'Computer':
        x = [rng.normal(size=(20, 5))]*3
    else:
        x = [np.exp(rng.normal(size=(n, 16))) for n in (20, 30)]
    return x, [rng.normal(size=len(a)) for a in x]


def check_run(name, method, adaptive=False, mapped=False):
    seed = 802
    x, y = synthetic(name)
    changed = [v.copy() for v in y]
    rng = np.random.default_rng(seed)
    # Mirror the independent within-task permutations. Move only test values,
    # preserving their distribution, including every task's mean and variance.
    for v in changed:
        test = rng.permutation(len(v))[round((.8 if method == 'MTPL' else .9)*len(v)):]
        v[test] = v[test[::-1]]
    rows, trace = run((x, y), method, name, seed, adaptive, rating_map=mapped)
    other, replay = run((x, changed), method, name, seed, adaptive, rating_map=mapped)
    assert trace == replay
    if adaptive:
        dry, dry_trace = run((x, y), method, name, seed, adaptive, validation_only=True)
        assert dry == [] and dry_trace == trace
    grid = candidates(name, method)
    assert len(trace) == len(arms(method))*14
    best = {}
    for part in arms(method):
        trials = [r for r in trace if r['part'] == part]
        assert [r['trial'] for r in trials] == list(range(14))
        best[part] = min(trials, key=lambda r: r['validation'])
        for trial, plan in zip(trials, grid, strict=True):
            for key, value in asdict(plan).items():
                if (adaptive and part == 'full' and trial['trial'] >= 8
                        and key in ('factor', 'fusion', 'l1')):
                    assert .25*value <= trial[key] <= 4*value
                else:
                    assert trial[key] == value
            assert 'rmse' not in trial and 'mae' not in trial and 'nmse' not in trial
    for label, source, target in [('start_at_full', 'full', 'start'),
                                   ('full_at_start', 'start', 'full')]:
        best[label] = next(t for t in trace if t['part'] == target
                           and t['trial'] == best[source]['trial'])
    assert {r['label'] for r in rows} == set(best)
    total = sum(map(len, y))
    for row, alt in zip(rows, other, strict=True):
        for key, value in best[row['label']].items():
            assert row[key] == value
        assert row['n_train'] == total*(6 if method == 'MTPL' else 7)//10
        assert row['n_val'] == total//5
        assert row['n_test'] == total-row['n_train']-row['n_val']
        expected_fit = total-row['n_test'] if method == 'MTPL' else row['n_train']
        assert row['n_fit'] == expected_fit
        assert all(k in row and 'fit_'+k in row for k in FIELDS)
        if row['part'] in ('linear', 'start'):
            assert all(row['fit_'+k] == '' for k in FIELDS)
        else:
            assert 0 <= row['fit_final'] <= row['fit_initial']
        assert set(row) == set(alt)
        assert all(row[k] == alt[k] for k in row if k not in ('rmse', 'mae', 'nmse'))
        assert not np.isclose(row['rmse'], alt['rmse'])


def test_runs():
    for name in ('Computer', 'Parkinsons'):
        for method in ('MTPL', 'MMTPL'):
            check_run(name, method)
    check_run('Computer', 'MTPL', adaptive=True)
    for method in ('MTPL', 'MMTPL'):
        check_run('Computer', method, mapped=True)


def main():
    test_lift()
    test_ties()
    test_runs()
    print('MTPL lift, matched selections, Optuna replay and test isolation passed.')


if __name__ == '__main__':
    main()
