"""Select on validation RMSE and pair both levels against the same controls."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from controlled import NAMES, provider
from fast_models import queries
from repeated import load, partition
from residual_step import grid
from slope_search import fields
from transfer_step import LABELS, compare
from tune import save

BASES = (1040270, 1050270, 1060270, 1070270)
RUNS = 20


def search(study, validation, target):
    """Keep independently selected predictors plus each arm at full's index."""
    q = queries(study.g, validation)
    winners, fixed, trials, cache = {}, {}, [], {}
    for i, p in enumerate(grid(study.name)):
        current = {}
        models = compare(study, p, cache)
        for label in LABELS:
            theta, info = models[label]
            score = study.score(theta, q, target)['rmse']
            if not np.isfinite(score):
                raise ArithmeticError('Invalid validation RMSE')
            row = dict(label=label, trial=i, validation=score, **fields(p), **info)
            trials.append(row)
            current[label] = row, theta
            if label not in winners or score < winners[label][0]['validation']:
                winners[label] = row, theta
        if winners['full'][0]['trial'] == i:
            fixed = current
    return dict(independent=winners, at_full=fixed), trials


def run(raw, name, seed, version, validation_only=False):
    mod = provider(name)
    if version == 'metric':
        if name != 'Parkinsons':
            raise ValueError('The acoustic metric requires Parkinsons')
        import voice9 as mod
    data = mod.transform(raw) if name == 'Parkinsons' else raw
    x, y = partition(*data, name, 'MMTPL', seed)
    study, val = mod.prepare(x[0], y[0], x[1])
    picked, trials = search(study, val, y[1])
    meta = dict(dataset=name, version=version, seed=seed, n_train=study.g.n,
                n_val=sum(map(len, y[1])))
    history = [dict(**meta, **r) for r in trials]
    if validation_only:
        return [], history
    test = x[2]
    if name == 'Parkinsons':
        extra = (y[0],) if version == 'metric' else ()
        train, test = mod.acoustic_coordinates(x[0], test, *extra)
        np.testing.assert_array_equal(study.g.x, np.vstack(train))
    q = queries(study.g, test)
    scores, evaluated = [], {}
    for policy, chosen in picked.items():
        for label, (r, theta) in chosen.items():
            key = label, r['trial']
            if key not in evaluated:
                evaluated[key] = study.score(theta, q, y[2])
            scores.append(dict(**meta, **r, selection=policy, n_test=sum(map(len, y[2])),
                               **evaluated[key]))
    return scores, history


def main():
    ap = ArgumentParser(description=__doc__)
    ap.add_argument('dataset', choices=NAMES)
    ap.add_argument('version', choices=('residual', 'metric'))
    ap.add_argument('--seeds', type=int, nargs='+', default=BASES)
    ap.add_argument('--repeats', type=int, default=RUNS)
    ap.add_argument('--validation-only', action='store_true')
    ap.add_argument('--cache', default='.cache')
    ap.add_argument('--out', type=Path, default=Path('results/transfer'))
    args = ap.parse_args()
    if args.repeats < 1 or min(args.seeds) < 0 or len(set(args.seeds)) != len(args.seeds):
        ap.error('Use distinct non-negative seeds and positive repeats')
    if any(a+args.repeats > b for a, b in zip(sorted(args.seeds), sorted(args.seeds)[1:])):
        ap.error('Seed ranges overlap')
    root = args.out/args.version
    root.mkdir(parents=True, exist_ok=True)
    raw = load(args.dataset, args.cache)
    for base in args.seeds:
        suffix = '_dev' if args.validation_only else ''
        stem = f'{args.dataset}_{base}{suffix}'
        dest, log = root/(stem+'.csv'), root/(stem+'_trials.csv')
        if dest.exists() or log.exists():
            ap.error('Use a fresh folder')
        tests, trace = [], []
        for seed in range(base, base+args.repeats):
            scores, t = run(raw, args.dataset, seed, args.version, args.validation_only)
            tests.extend(scores)
            trace.extend(t)
            save(log, trace)
            save(dest, tests)
            print(args.dataset, args.version, seed, flush=True)


if __name__ == '__main__':
    main()
