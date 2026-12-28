"""MMTPL joint-only fitting, with a fixed grid and a warm-started Optuna study."""
from argparse import ArgumentParser
from dataclasses import replace
from pathlib import Path

import numpy as np

from controlled import NAMES, provider, sampler
from fast_models import queries
from repeated import load, partition
from residual_step import grid
from slope_search import fields
from transfer_step import fit_full
from tune import save

SEEDS = range(1090270, 1090290)
WARM = 8
BOUNDS = {'Computer': (.5, 1.125), 'Parkinsons': (.25, .875)}


def profile(options, index, gain, scale):
    p = options[index]
    return replace(p, plan=replace(p.plan, residual=gain, fusion=p.plan.fusion*scale))


def select(study, validation, truth, seed, modes=('grid', 'tpe')):
    """Share only the eight common warm trials. Keep both budgets at fourteen."""
    if not modes or len(set(modes)) != len(modes) or not set(modes) <= {'grid', 'tpe'}:
        raise ValueError('Choose grid, tpe or both')
    q = queries(study.g, validation)
    options = list(grid(study.name))
    cache, warm, winners, trace = {}, {}, {}, []
    for mode in modes:
        search = sampler(seed) if mode == 'tpe' else None
        for i, p in enumerate(options):
            idx, gain, scale = i, p.plan.residual, 1.
            if search is not None:
                if i < WARM:
                    search.enqueue_trial(dict(template=i, gain=gain, scale=scale))
                trial = search.ask()
                idx = trial.suggest_categorical('template', list(range(WARM)))
                gain = trial.suggest_float('gain', *BOUNDS[study.name])
                scale = trial.suggest_float('scale', .25, 4., log=True)
                p = profile(options, idx, gain, scale)
            if i in warm:
                original, theta, log, cost = warm[i]
                if p != original:
                    raise ArithmeticError('Warm profiles diverged')
            else:
                theta, log = fit_full(study, p, cache)
                cost = study.score(theta, q, truth)['rmse']
                if not np.isfinite(cost):
                    raise ArithmeticError('Invalid validation RMSE')
                if i < WARM:
                    warm[i] = p, theta, log, cost
            if search is not None:
                search.tell(trial, cost)
            row = dict(mode=mode, trial=i, validation=cost, template=idx, scale=scale,
                       **fields(p), **log)
            trace.append(row)
            if mode not in winners or cost < winners[mode][0]['validation']:
                winners[mode] = row, theta
    return winners, trace


def run(raw, name, seed):
    """Use the original coordinate pipeline for both arms."""
    mod = provider(name)
    data = mod.transform(raw) if name == 'Parkinsons' else raw
    x, y = partition(*data, name, 'MMTPL', seed)
    study, val = mod.prepare(x[0], y[0], x[1])
    winners, trials = select(study, val, y[1], seed)
    test = mod.acoustic_coordinates(x[0], x[2])[1] if name == 'Parkinsons' else x[2]
    q = queries(study.g, test)
    meta = dict(dataset=name, seed=seed, n_train=study.g.n, n_val=sum(map(len, y[1])))
    scores = [dict(**meta, **r, n_test=sum(map(len, y[2])), **study.score(theta, q, y[2]))
              for r, theta in winners.values()]
    return scores, [dict(**meta, **r) for r in trials]


def audit(folder):
    from statistics import mean, stdev
    from audit_controlled import ERRORS, files
    from audit_joint import COUNTS
    from audit_transfer import diagnostics
    from audit_tuning import check
    for name in NAMES:
        train, val, test, tasks = COUNTS[name]
        options = list(grid(name))
        scores, trace = files(folder, name)
        check(len(scores) == 2*len(SEEDS) and len(trace) == 14*len(scores), 'Invalid grid size')
        pairs = []
        for seed in SEEDS:
            warm = {}
            pair = {}
            for mode in ('grid', 'tpe'):
                def match(r):
                    return int(r['seed']) == seed and r['mode'] == mode
                rows = list(filter(match, trace))
                check([int(r['trial']) for r in rows] == list(range(14)), 'Bad trial indices')
                for i, r in enumerate(rows):
                    j, gain, scale = int(r['template']), float(r['residual']), float(r['scale'])
                    check(name == r['dataset'] and int(r['n_train']) == train and int(r['n_val']) == val
                          and not set((*ERRORS, 'n_test', 'undefined')).intersection(r), 'Bad fold')
                    check(0 <= float(r['validation']) < np.inf, 'Invalid validation')
                    if mode == 'grid' or i < WARM:
                        check(j == i and scale == 1., 'Bad template')
                        p = options[i]
                    else:
                        low, high = BOUNDS[name]
                        check(0 <= j < WARM and low <= gain <= high and .25 <= scale <= 4.,
                              'Off-domain trial')
                        p = profile(options, j, gain, scale)
                    check(all(float(r[k]) == v for k, v in fields(p).items()), 'Profile changed')
                    diagnostics(dict(r, label='full'))
                    if i < WARM:
                        a = dict(r, mode='shared')
                        check(warm.setdefault(i, a) == a, 'Inconsistent warm trial')
                selected = list(filter(match, scores))
                best = min(rows, key=lambda r: float(r['validation']))
                check(len(selected) == 1 and all(selected[0][k] == v for k, v in best.items()),
                      'Wrong validation winner')
                row = pair[mode] = selected[0]
                check(int(row['n_test']) == test and all(0 <= float(row[k]) < np.inf for k in ERRORS),
                      'Invalid test results')
            check(pair['grid']['undefined'] == pair['tpe']['undefined']
                  and 0 <= int(pair['grid']['undefined']) < tasks, 'Invalid coverage')
            if int(pair['grid']['trial']) == int(pair['tpe']['trial']) < WARM:
                check(all(pair['grid'][k] == pair['tpe'][k] for k in ERRORS), 'Changed shared model')
            pairs.append(pair)
        for key in ERRORS:
            a, b = [[float(p[m][key]) for p in pairs] for m in ('grid', 'tpe')]
            wins = sum(y < x for x, y in zip(a, b))
            ties = sum(y == x for x, y in zip(a, b))
            print(f'{name} {key} grid {mean(a):.7f} TPE {mean(b):.7f} SD {stdev(b):.7f} '
                  f'TPE wins {wins}/{len(a)}, ties {ties}')


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=(*NAMES, 'audit'))
    parser.add_argument('--cache', default='.cache')
    parser.add_argument('--out', type=Path, default=Path('results/tuning_transfer'))
    args = parser.parse_args()
    if args.action == 'audit':
        audit(args.out)
    else:
        args.out.mkdir(parents=True, exist_ok=True)
        tests = args.out/(args.action+'.csv')
        trials = args.out/(args.action+'_trials.csv')
        if tests.exists() or trials.exists():
            parser.error('Choose a fresh output folder')
        data = load(args.action, args.cache)
        scores, history = [], []
        for seed in SEEDS:
            a, b = run(data, args.action, seed)
            scores.extend(a)
            history.extend(b)
            print(args.action, seed, flush=True)
        save(tests, scores)
        save(trials, history)
