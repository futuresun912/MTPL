"""Offline tests for the School prior plus optional coefficient timings."""
import argparse
import numpy as np
import optuna
from school5 import SchoolPrior, COLUMNS, SHARED_RIDGE, MEDIAN_FRACTION, experiment


def example():
    rng = np.random.default_rng(810)
    x = [rng.normal(size=(n, 27)) for n in [30, 32, 35]]
    for u in x:
        u[:, 7:10] = (np.arange(len(u))[:, None] % 4 == np.arange(3)).astype(float)
    y = [u[:, 0] + 2*u[:, 7] + rng.normal(size=len(u)) for u in x]
    return x, y


def check_prior():
    x, y = example()
    z = np.vstack(x)
    xs = [np.column_stack(((a-z.mean(0))/z.std(0), np.ones(len(a)))) for a in x]
    prior = SchoolPrior(xs, y)
    c = prior.coefficients(30., 22., 6.)
    # Simultaneously solve for all task deviations and the common vector.
    matrix = np.zeros((len(z), 28 + 7*len(xs)))
    matrix[:, :28] = np.vstack(xs)
    for t, a in enumerate(xs):
        matrix[prior.task == t, 28+t*7:28+(t+1)*7] = a[:, COLUMNS]
    reg = [SHARED_RIDGE]*28 + ([30.]*3 + [22.]*3 + [6.])*len(xs)
    dense = np.linalg.solve(matrix.T @ matrix + np.diag(reg), matrix.T @ prior.y)
    ref = np.tile(dense[:28], (len(x), 1))
    ref[:, COLUMNS] += dense[28:].reshape(len(x), 7)
    np.testing.assert_allclose(c, ref, atol=1e-11)
    actual = prior.location(c)
    change = np.einsum('ij,ij->i', prior.x, (actual-c)[prior.task])
    residual = prior.y - np.einsum('ij,ij->i', prior.x, c[prior.task])
    for k in np.unique(prior.group):
        mask = prior.group == k
        expected = 0. if k < 0 else MEDIAN_FRACTION*np.median(residual[mask])
        np.testing.assert_allclose(change[mask], expected, atol=1e-11)
    np.testing.assert_array_equal(prior.group == -1, z[:, 7:10].sum(1) == 0)


def check_experiment():
    x, y = example()
    seed = 181
    perm = np.random.default_rng(seed)
    changed = [v.copy() for v in y]
    for v in changed:
        v[perm.permutation(len(v))[round(.8*len(v)):]] += 100.
    row, logs = experiment((x, y), seed, extra=1)
    other, logs2 = experiment((x, changed), seed, extra=1)
    assert len(logs) == len(logs2) == 9
    for a, b in zip(logs, logs2):
        assert a['initial'] >= a['warm_objective'] >= a['final']
        for k in ('validation', 'initial', 'final', 'factor', 'fusion', 'l1'):
            np.testing.assert_allclose(a[k], b[k], atol=1e-11)
    assert row[0]['index'] == other[0]['index'] == np.argmin([r['validation'] for r in logs])
    assert other[0]['rmse'] > row[0]['rmse'] + 90
    assert experiment((x, y), seed, extra=0, validation_only=True)[0] == []


def timing(cache, output):
    """Compare only the eight initial coefficient estimates, including setup."""
    from itertools import product
    from pathlib import Path
    from statistics import median
    from time import process_time
    from mt_search import load, mixed_start, partition, templates
    from tune import save

    file = Path(output)
    if file.exists():
        raise FileExistsError(file)
    xs, ys = partition(*load('School', cache), 'School', 'MTPL', 150270)
    x, y = xs[0], ys[0]
    old = templates('School')
    grid = list(product((256., 512.), (128., 256.), (8., 16.)))

    def previous():
        result = []
        for t in old:
            scale = np.ones(28)
            scale[7:10] = t.reg
            coef = mixed_start([v*scale for v in x], y, t.param.ridge, t.arg)
            result.append(coef * scale)
        return result

    def structured():
        prior = SchoolPrior(x, y)
        return [prior.location(prior.coefficients(*p)) for p in grid]

    rows = []
    for i in range(8):
        row = {'pair': i}
        for fn in ((previous, structured) if i % 2 else (structured, previous)):
            start = process_time()
            values = fn()
            row[fn.__name__] = process_time()-start
            assert len(values) == 8 and np.isfinite(values).all()
        if i:
            rows.append(row)
    file.parent.mkdir(parents=True, exist_ok=True)
    save(file, rows)
    for key in ('previous', 'structured'):
        print(key, 'median CPU seconds', median(r[key] for r in rows))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--timing', help='CSV for the optional eight-start timing check')
    parser.add_argument('--cache', default='.cache')
    args = parser.parse_args()
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    check_prior()
    check_experiment()
    print('School prior, median projection, selection and test isolation passed.')
    if args.timing:
        timing(args.cache, args.timing)
