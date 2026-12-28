"""Refit MMTPL joint winners in isolation and check test coverage from raw splits."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from audit_controlled import files
from audit_transfer import CASES, ERRORS, verify
from controlled import provider
from fast_models import native_predict, queries
from repeated import load, partition
from residual_step import grid
from transfer import BASES, RUNS
from transfer_step import fit_full
from tune import save


def replay(raw, name, version, row):
    seed = int(row['seed'])
    mod = provider(name)
    if version == 'metric':
        import voice9 as mod
    raw = mod.transform(raw) if name == 'Parkinsons' else raw
    x, y = partition(*raw, name, 'MMTPL', seed)
    study, val = mod.prepare(x[0], y[0], x[1])
    profile = list(grid(name))[int(row['trial'])]
    theta, log = fit_full(study, profile, {})
    for key, value in log.items():
        np.testing.assert_allclose(value, float(row[key]), rtol=1e-10, atol=1e-11)
    cost = study.score(theta, queries(study.g, val), y[1])['rmse']
    np.testing.assert_allclose(cost, float(row['validation']), rtol=1e-11)
    test = x[2]
    if name == 'Parkinsons':
        extra = (y[0],) if version == 'metric' else ()
        test = mod.acoustic_coordinates(x[0], test, *extra)[1]
    sizes = np.array(list(map(len, y[2])))
    pred = native_predict(theta, queries(study.g, test))+np.repeat(study.mu, sizes)
    err = np.split(np.concatenate(y[2])-pred, np.cumsum(sizes)[:-1])
    mse = np.array([np.mean(e*e) for e in err])
    var = np.array([np.var(t, ddof=1) for t in y[2]])
    valid = var > 1e-15
    if (~valid).sum() != int(row['undefined']):
        raise ValueError('Zero-variance count differs from test data')
    contributions = sizes[valid]*mse[valid]/var[valid]/sizes[valid].sum()
    scores = dict(rmse=np.average(np.sqrt(mse), weights=sizes), nmse=contributions.sum(),
                  mae=np.mean(np.abs(np.concatenate(err))))
    for key in ERRORS:
        np.testing.assert_allclose(scores[key], float(row[key]), rtol=1e-10, atol=1e-11)
    return dict(dataset=name, version=version, seed=seed, trial=row['trial'],
                tasks=len(sizes), undefined=int((~valid).sum()), excluded_rows=sizes[~valid].sum(),
                min_positive_variance=var[valid].min(), max_nmse_contribution=contributions.max(),
                **scores)


def run(folder, cache):
    output = []
    for name, version in CASES:
        raw = load(name, cache)
        for base in BASES:
            tests, history = files(folder/version, f'{name}_{base}')
            seeds = range(base, base+RUNS)
            winners = verify(tests, history, name, version, seeds)
            for seed in seeds:
                output.append(replay(raw, name, version, winners[seed, 'full', 'independent']))
            print(name, version, base, 'matched', flush=True)
    path = folder/'replay.csv'
    if path.exists():
        raise FileExistsError(path)
    save(path, output)


if __name__ == '__main__':
    ap = ArgumentParser(description=__doc__)
    ap.add_argument('folder', type=Path)
    ap.add_argument('--cache', default='.cache')
    args = ap.parse_args()
    run(args.folder, args.cache)
