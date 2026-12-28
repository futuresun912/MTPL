"""Joint-only v12 tuning, with matched grid and Optuna budgets. See tune12.md."""
from argparse import ArgumentParser
from dataclasses import replace
from pathlib import Path

import numpy as np

import ratings12 as rating
import voice12 as voice
from audit_tuning import check
from controlled import sampler
from fast_models import queries
from repeated import load, partition
from tune import save

CASES = ('MTPL', 'MMTPL', 'residual', 'metric')
SEEDS = range(1320270, 1320275)
MODES = ('grid', 'tpe')
WARM = 8


def options(case):
    if case not in CASES:
        raise ValueError(case)
    return rating.candidates(case) if case in rating.METHODS else list(voice.grid(voice.NAME))


def suggest(search, index, base):
    """Keep each warm start fixed and adapt the three target penalties."""
    if index < WARM:
        search.enqueue_trial(dict(template=index, factor=1., fusion=1., l1=1.))
    trial = search.ask()
    choice = trial.suggest_categorical('template', list(range(WARM)))
    scales = {key: trial.suggest_float(key, .25, 4., log=True)
              for key in ('factor', 'fusion', 'l1')}
    p = base[choice]
    plan = getattr(p, 'plan', p)
    update = replace(plan, **{k: v*getattr(plan, k) for k, v in scales.items()})
    return trial, choice, replace(p, plan=update) if hasattr(p, 'plan') else update


def select(case, seed, fit_score, modes=MODES):
    """fit_score takes one profile and can only access training and validation."""
    if not modes or len(set(modes)) != len(modes) or not set(modes) <= set(MODES):
        raise ValueError('Choose grid and/or tpe once each')
    base = options(case)
    best, history, warm = {}, [], {}
    for mode in modes:
        search = sampler(seed) if mode == 'tpe' else None
        for i, p in enumerate(base):
            choice = i
            if search is not None:
                trial, choice, p = suggest(search, i, base)
            if i in warm:
                original, theta, cost = warm[i]
                check(p == original, 'Inconsistent common warm profile')
            else:
                theta, cost = fit_score(p)
                check(0 <= cost < np.inf, 'Invalid validation RMSE')
                if i < WARM:
                    warm[i] = p, theta, cost
            if search is not None:
                search.tell(trial, cost)
            plan = getattr(p, 'plan', p)
            row = dict(case=case, seed=seed, mode=mode, trial=i, template=choice,
                       factor=plan.factor, fusion=plan.fusion, l1=plan.l1, validation=cost)
            history.append(row)
            if mode not in best or cost < best[mode][0]['validation']:
                best[mode] = row, theta, p
    return best, history


def run(raw, case, seed, modes=MODES, *, reference=False, folds=4, sparse=False, compact=False):
    """Use two folds or sparse voice only when explicitly requested."""
    if compact and (sparse or reference or case in rating.METHODS):
        raise ValueError('Use compact only for the v14 voice study')
    ratings = case in rating.METHODS
    if (folds not in (2, 4) or (folds != 4 and (reference or not ratings)) or
            (sparse and (reference or ratings))):
        raise ValueError('Incompatible calibration or sparsity setting')
    name, method = ('Computer', case) if ratings else (voice.NAME, 'MMTPL')
    data = raw if ratings else voice.voice_prior.transform(raw)
    x, y = partition(*data, name, method, seed)
    if ratings:
        fold = rating.prepare(method, x[0], y[0], x[1])
        beta = None if reference else rating.learn(fold, folds=folds)
        study, qv = fold.study, fold.q

        def fit(p):
            if reference:
                _, pair, cfg, bound, last = rating.original(fold, p)
                info = rating.prepare_step(fold.g, pair, fold.fields)
                prior = rating.proposal(fold.g, pair, info)
                return rating.update(fold.g, pair, prior, cfg, bound, last)[0]
            return rating.models(fold, p, beta, full_only=True)['full'][0]
    else:
        mod = voice.voice9 if case == 'metric' else voice.voice_prior
        study, val = mod.prepare(x[0], y[0], x[1])
        qv, cache = queries(study.g, val), {}

        accepted = {}
        if compact:
            from voice14 import models as fn
        elif sparse:
            from voice13 import models as fn
        else:
            fn = voice.voice11.models if reference else voice.models

        def fit(p):
            theta, log = fn(study, p, cache, case, full_only=True)['full']
            if compact:
                accepted[p] = log['accepted']
            return theta

    def score(p):
        theta = fit(p)
        return theta, study.score(theta, qv, y[1])['rmse']

    best, history = select(case, seed, score, modes)
    if compact:
        for record in history:
            record['variant'] = 'compact'
    elif folds != 4 or sparse:
        for record in history:
            record['variant'] = 'sparse' if sparse else 'two_folds'
    refit = method == 'MTPL'
    if refit:
        train = [np.vstack(pair) for pair in zip(*x[:2], strict=True)]
        labels = [np.concatenate(pair) for pair in zip(*y[:2], strict=True)]
        fold = rating.prepare(method, train, labels, x[2])
        beta, study = (None if reference else rating.learn(fold, folds=folds)), fold.study
    test = x[2]
    if not ratings:
        extra = (y[0],) if case == 'metric' else ()
        test = mod.acoustic_coordinates(x[0], x[2], *extra)[1]
    qt, results, refits = queries(study.g, test), [], {}
    for row, theta, p in best.values():
        if refit:
            # A common winner needs just one refit.
            if p not in refits:
                refits[p] = fit(p)
            theta = refits[p]
        if compact:
            row = dict(row, accepted=accepted[p])
        results.append(dict(**row, n_fit=study.g.n, n_test=sum(map(len, y[2])),
                            **study.score(theta, qt, y[2])))
    return results, history


if __name__ == '__main__':
    ap = ArgumentParser(description=__doc__)
    ap.add_argument('case', choices=CASES)
    ap.add_argument('--cache', default='.cache')
    ap.add_argument('--out', type=Path, default=Path('results/tune12'))
    ap.add_argument('--mode', choices=(*MODES, 'both'), default='both')
    ap.add_argument('--folds', type=int, choices=(2, 4), default=4,
                    help='Inner folds for Computer only')
    voice_mode = ap.add_mutually_exclusive_group()
    voice_mode.add_argument('--compact', action='store_true', help='3N Parkinsons budget')
    voice_mode.add_argument('--sparse', action='store_true', help='Matched-budget Parkinsons model')
    args = ap.parse_args()
    if ((args.sparse or args.compact) and args.case in rating.METHODS) or (
            args.folds == 2 and args.case not in rating.METHODS):
        ap.error('Choose --sparse or --compact for voice or --folds 2 for ratings')
    modes = MODES if args.mode == 'both' else (args.mode,)
    args.out.mkdir(parents=True, exist_ok=True)
    suffix = '_compact' if args.compact else '_sparse' if args.sparse else ''
    prefix = args.case + ('_two' if args.folds == 2 else suffix)
    dest, log = [args.out/(prefix+s) for s in ('.csv', '_trials.csv')]
    if log.exists() or dest.exists():
        ap.error('Choose fresh paths')
    raw = load('Computer' if args.case in rating.METHODS else voice.NAME, args.cache)
    scores, trace = [], []
    for seed in SEEDS:
        tests, trials = run(raw, args.case, seed, modes, folds=args.folds,
                            sparse=args.sparse, compact=args.compact)
        scores.extend(tests)
        trace.extend(trials)
        save(log, trace)
        save(dest, scores)
        print(args.case, seed, flush=True)
