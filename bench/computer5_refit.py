"""Optional 90% Computer refit using only v5 validation logs for selection."""
from argparse import ArgumentParser
from dataclasses import fields
from pathlib import Path

import numpy as np

from audit_tuning import check, read
from computer5 import ComputerStudy
from fast_models import parameters, queries
from paired_levels import Plan
from repeated import load, partition
from tune import save


LEVELS = ('full', 'local', 'global')


def winners(history, seed, budget=14):
    """Use one seed's validation trials. Reject files containing test columns."""
    rows = [r for r in history if int(r['seed']) == seed]
    check(len(rows) == len(LEVELS)*budget and all(
        r['dataset'] == 'Computer' and 'spread_pool' in r and
        not {'rmse', 'mae', 'nmse', 'pre_rmse'}.intersection(r) and
        0 <= float(r['validation']) < float('inf') for r in rows),
        'Expected v5 Computer validation history')
    choices = {}
    for level in LEVELS:
        group = [r for r in rows if r['part'] == level]
        check([int(r['trial']) for r in group] == list(range(budget)), 'Incomplete trials')
        best = min(group, key=lambda r: float(r['validation']))
        plan = Plan(**{f.name: float(best[f.name]) for f in fields(Plan)})
        choices[level] = int(best['trial']), float(best['validation']), plan
    return choices


def refit(train, responses, choices):
    """Fit all models before receiving any query rows or test responses."""
    features = np.vstack(train)[:, :-1]
    center, scale = features.mean(0), features.std(0)
    scale[scale < 1e-10] = 1.

    def transform(xs):
        return [np.column_stack(((x[:, :-1]-center)/scale, np.ones(len(x)))) for x in xs]

    study = ComputerStudy(transform(train), responses)
    models = {}
    for part in LEVELS:
        trial, score, plan = choices[part]
        theta, info = study.model(plan, part)
        a, b = study.initialize(plan)
        if part == 'global':
            b[study.g.T:] = 0
        start = parameters(study.g, a, b)
        models[part] = theta, start, dict(part=part, trial=trial, validation=score,
                                         **vars(plan), **info)
    return study, models, transform


def run(raw, seed, choices):
    x, y = partition(*raw, 'Computer', 'MMTPL', seed)
    train = [np.vstack(pair) for pair in zip(*x[:2], strict=True)]
    responses = [np.concatenate(pair) for pair in zip(*y[:2], strict=True)]
    study, models, transform = refit(train, responses, choices)
    test = queries(study.g, transform(x[2]))
    rows = []
    for theta, start, info in models.values():
        before = study.score(start, test, y[2])
        rows.append(dict(seed=seed, dataset='Computer', n_train=study.g.n,
                         **info, pre_rmse=before['rmse'], pre_mae=before['mae'],
                         pre_nmse=before['nmse'], **study.score(theta, test, y[2])))
    return rows


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('--cache', default='.cache')
    p.add_argument('--seeds', type=int, nargs='+', default=[60270, 70270, 100270, 150270])
    p.add_argument('--repeats', type=int, default=10)
    args = p.parse_args()
    seeds = [i for s in args.seeds for i in range(s, s+args.repeats)]
    if not seeds or min(seeds) < 0 or len(set(seeds)) != len(seeds):
        p.error('Invalid or overlapping seeds')
    raw = load('Computer', args.cache)
    target = args.root/'refit'
    target.mkdir(parents=True, exist_ok=True)
    for base in args.seeds:
        path = target/f'Computer_{base}.csv'
        if path.exists():
            p.error('Choose a new refit folder')
        trials = read(args.root/'v5'/f'Computer_{base}_trials.csv')
        rows = []
        for seed in range(base, base+args.repeats):
            rows.extend(run(raw, seed, winners(trials, seed)))
        save(path, rows)
        print('90% refit', base, flush=True)


if __name__ == '__main__':
    main()
