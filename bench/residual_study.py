"""Compare linear starts, residual updates and v8 on the same held-out rows."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from controlled import NAMES, provider
from fast_models import queries
from repeated import load, partition
from slope_search import ARMS, distinct_profiles, fields, initial, profiles, solve
from tune import save

BASES = (940270, 950270, 960270, 970270)
RUNS = 20


def candidates(name, version):
    if version not in ("v8", "residual", "metric"):
        raise ValueError(version)
    if version == 'v8':
        return list(profiles(name))
    from residual_step import grid
    return list(grid(name))


def search(study, validation, target, version):
    """Select independently for each arm, without receiving the test fold."""
    q = queries(study.g, validation)
    winners, trials, cache = {}, [], {}
    options = candidates(study.name, version)
    distinct = version == 'v8' and study.name == 'Computer'
    if distinct:
        alt = list(distinct_profiles())
    for i, p in enumerate(options):
        if version == 'v8':
            pair = initial(study, p, cache)
            models = {k: solve(study, p, pair, k) for k in ('start', *ARMS)
                      if not (distinct and k == 'global')}
            if distinct:
                models['global'] = solve(study, alt[i], initial(study, alt[i], cache), 'global')
        else:
            from residual_step import train
            models = train(study, p, cache)
        for label, (theta, info) in models.items():
            score = study.score(theta, q, target)['rmse']
            profile = alt[i] if distinct and label == 'global' else p
            row = dict(label=label, trial=i, validation=score, **fields(profile), **info)
            trials.append(row)
            if label not in winners or score < winners[label][0]['validation']:
                winners[label] = row, theta
    return winners, trials


def run(raw, name, seed, version, validation_only=False):
    mod = provider(name)
    if version == 'metric':
        if name != 'Parkinsons':
            raise ValueError('The acoustic metric requires Parkinsons')
        import voice9 as mod
    data = mod.transform(raw) if name == 'Parkinsons' else raw
    x, y = partition(*data, name, 'MMTPL', seed)
    study, val = mod.prepare(x[0], y[0], x[1])
    picked, trials = search(study, val, y[1], version)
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
    scores = [dict(**meta, **r, n_test=sum(map(len, y[2])), **study.score(theta, q, y[2]))
              for r, theta in picked.values()]
    return scores, history


def main():
    ap = ArgumentParser(description=__doc__)
    ap.add_argument('dataset', choices=NAMES)
    ap.add_argument('version', choices=('v8', 'residual', 'metric'))
    ap.add_argument('--seeds', type=int, nargs='+', default=BASES)
    ap.add_argument('--repeats', type=int, default=RUNS)
    ap.add_argument('--validation-only', action='store_true')
    ap.add_argument('--cache', default='.cache')
    ap.add_argument('--out', type=Path, default=Path('results/residual'))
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
