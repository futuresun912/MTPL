"""RF1 sensitivity to extreme gradients and matched full/local MMTPL tuning.

Run from the repository root. See RF_GUARD.md for the protocol and limits.
"""
import argparse
import csv
from dataclasses import replace
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import optuna
from scipy.spatial import cKDTree

from large import evaluate, load, metrics, neighbors, partition, plans, robust_inputs, train
from tune_large import stable_start, warmup


def guarded_start(x, ys, edges, p, a, slopes, local):
    """Bound only slope estimates for tasks with an extreme training range.

    The original responses still determine the ridge, the values at training
    centers, and every evaluation of the MMTPL objective.
    """
    y = np.asarray(ys)
    lo, hi = np.quantile(y, [.002, .998], axis=1)
    extreme = np.ptp(y, axis=1) > 2 * (hi - lo)
    proxy = y.copy()
    proxy[extreme] = np.clip(y[extreme], lo[extreme, None], hi[extreme, None])
    warmup(x, proxy, edges, p, a, slopes, local)
    for t in np.flatnonzero(extreme):
        grad = local[t, :, :-1] * a[t, :-1]
        shift = np.einsum('ij,ij->i', grad, x[:, :-1])
        energy = np.sqrt(np.einsum('ij,ij->i', grad, grad) + shift**2)
        ratio = np.minimum(1., np.quantile(energy, .9) / np.maximum(energy, 1e-15))
        local[t, :, :-1] *= ratio[:, None]
        local[t, :, -1] += (1 - ratio) * shift / a[t, -1]


def search(seed, x, centered, edges, query, targets, means, local_only, extra):
    """Select using only training and validation data."""
    start = perf_counter()
    study = optuna.create_study(sampler=optuna.samplers.TPESampler(
        seed=seed, n_startup_trials=4), direction='minimize')
    ref = plans('RF1')[1]
    fields = ('ridge', 'local', 'factor', 'fusion', 'l1')
    for init, param in [
        ('stable', ref),
        ('guard', ref),
        ('guard', replace(ref, ridge=64., local=1., fusion=.0625)),
        ('guard', replace(ref, ridge=4., local=.875, factor=.25, l1=.00390625))
    ]:
        study.enqueue_trial(dict(init=init, **{k: getattr(param, k) for k in fields}))
    # Give the normalized error a scale comparable to raw prediction units.
    weight = .25 * np.median(np.std(centered, axis=1))
    best = np.inf
    history = []
    for i in range(4 + extra):
        trial = study.ask()
        init = trial.suggest_categorical('init', ['stable', 'guard'])
        p = replace(ref,
                    ridge=trial.suggest_float('ridge', 1., 256., log=True),
                    local=trial.suggest_float('local', .5, 1.1),
                    factor=trial.suggest_float('factor', 1/64, 4., log=True),
                    fusion=trial.suggest_float('fusion', 1/512, 1., log=True),
                    l1=trial.suggest_float('l1', 1/2048, .25, log=True))
        tic = perf_counter()
        model = train(x, centered, edges, p, local_only=local_only,
                      warmup=guarded_start if init == 'guard' else stable_start)
        fit_s = perf_counter() - tic
        h = model[-1]
        val = metrics(targets, evaluate(model, query, means))
        score = val['rmse'] + weight * np.sqrt(val['nmse'])
        if (not np.isfinite(score) or val['undefined'] or not np.isfinite(h).all()
                or np.any(np.diff(h) > 0)):
            raise FloatingPointError('Invalid validation metric or fitting trajectory')
        study.tell(trial, float(score))
        history.append(dict(trial=i, init=init, **vars(p), steps=len(h)-1,
                            initial=h[0], final=h[-1], val_rmse=val['rmse'],
                            val_mae=val['mae'], val_nmse=val['nmse'], weight=weight,
                            score=score, fit_s=fit_s))
        if score < best:
            best, winner, saved = score, i, model
        del model
    return history, winner, saved, perf_counter() - start


def run(raw, seed, extra=4):
    xs, ys = partition(*raw, 'RF1', 'MMTPL', seed)
    start = perf_counter()
    xs = robust_inputs(xs)
    x = xs[0][0]
    tree = cKDTree(x)
    edges = neighbors(x, x, True, tree)
    validation = neighbors(x, xs[1][0], False, tree)
    means = np.mean(ys[0], axis=1)
    centered = np.asarray(ys[0]) - means[:, None]
    info = dict(method='MMTPL', dataset='RF1', seed=seed, n_train=len(x),
                n_val=len(xs[1][0]), n_test=len(xs[2][0]),
                native=int(bool(os.environ.get('MTPL_LARGE_LIB'))),
                optuna_version=optuna.__version__, setup_s=perf_counter()-start)
    trials, selected = [], []
    for mode in ('full', 'local'):
        trace, winner, model, seconds = search(
            seed, x, centered, edges, validation, ys[1], means, mode == 'local', extra)
        rows = [dict(info, mode=mode, **r) for r in trace]
        trials.extend(rows)
        selected.append((dict(rows[winner], search_s=seconds), model))

    # Both methods have selected their own winner before test scoring.
    test = neighbors(x, xs[2][0], False, tree)
    results = []
    for row, fitted in selected:
        pred = evaluate(fitted, test, means)
        scores = metrics(ys[2], pred)
        if scores['undefined'] or not np.isfinite(list(scores.values())).all():
            raise FloatingPointError('Undefined test metric')
        task_nmse = ((np.asarray(ys[2])-pred.reshape(len(means), -1))**2).mean(axis=1)
        task_nmse /= np.var(ys[2], axis=1, ddof=1)
        results.append(dict(row, **scores, **{
            f'nmse_{t+1}': z for t, z in enumerate(task_nmse)}))
    return results, trials


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--cache', default='.cache')
    ap.add_argument('--out', type=Path, default=Path('results/rf_guard'))
    ap.add_argument('--seed', type=int, default=100270)
    ap.add_argument('--repeats', type=int, default=10)
    ap.add_argument('--extra', type=int, default=4)
    args = ap.parse_args()
    if args.repeats < 1 or not 0 <= args.seed <= 2**32-args.repeats or args.extra < 0:
        ap.error('Invalid repeats, seed range or additional trial count')
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    raw = load('RF1', args.cache)
    args.out.mkdir(parents=True, exist_ok=True)
    base = args.out / f'rf_guard_{args.seed}.csv'
    log = base.with_name(base.stem + '_trials.csv')
    if base.exists() or log.exists():
        ap.error('Output exists, use a fresh --out or seed')
    with base.open('x', newline='') as summary, log.open('x', newline='') as history:
        for seed in range(args.seed, args.seed + args.repeats):
            results, trials = run(raw, seed, args.extra)
            if seed == args.seed:
                writer = csv.DictWriter(summary, fieldnames=results[0])
                trace = csv.DictWriter(history, fieldnames=trials[0])
                writer.writeheader()
                trace.writeheader()
            writer.writerows(results)
            trace.writerows(trials)
            summary.flush()
            history.flush()
            print(seed, [row['trial'] for row in results],
                  round(sum(row['search_s'] for row in results), 2), flush=True)


if __name__ == '__main__':
    main()
