"""Tune the two MATLAB solvers using Optuna and GNU Octave.

    python bench/tune_octave.py MTPL --trials 8 --warm-steps 2
    python bench/tune_octave.py MMTPL --input split.mat --center 1 .1 .01

Without --input, use the released synthetic graph. The 80/20 outer
partitions match toy_holdout.m. Reserve 20% of each training partition for
validation and refit on 80% only after selection. The graph supplies groups.

For your own data, save a MATLAB v7 file with X,Y,S in solver format,
Q,V as validation feature and response cells, and edge{t} mapping validation
rows to training columns as in network_predict. Use training-only transforms.
No test data are needed. The selected model stays fitted to X,Y. Load
best.mat and call network_predict(newQ,theta,newEdge) using the same training
column order. Its pred field contains validation predictions in this mode,
outer test predictions for the toy demonstration.
"""
import argparse
import csv
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from scipy.io import loadmat, savemat

ROOT = Path(__file__).resolve().parents[1]
NAMES = ('lambda1', 'lambda2', 'lambda3')


def write(path, rows):
    with path.open('w', newline='') as f:
        out = csv.DictWriter(f, fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('method', choices=['MTPL', 'MMTPL'])
    ap.add_argument('--input', type=Path, help='custom training/validation MAT file')
    ap.add_argument('--out', type=Path, default=Path('results/adapter'))
    ap.add_argument('--octave', default='octave-cli')
    ap.add_argument('--trials', type=int, default=8)
    ap.add_argument('--warm-steps', type=int, default=2, help='maximum warm-up length, 0 disables')
    ap.add_argument('--outer', type=int, default=40, help='main outer iteration limit')
    ap.add_argument('--seed', type=int, default=62000)
    ap.add_argument('--rank', type=int, default=6, help='MTPL basis count')
    ap.add_argument('--center', nargs=3, type=float, help='reference penalties in solver order')
    ap.add_argument('--init', type=int, choices=[0, 1, 2, 3], help='override solver initialization')
    args = ap.parse_args()
    if min(args.trials, args.rank, args.outer) < 1 or args.warm_steps < 0 or not 0 <= args.seed < 2**32:
        ap.error('Invalid iteration budget, rank or seed')
    if args.input and not args.input.is_file():
        ap.error('Missing input MAT file')
    try:
        import optuna
    except ImportError:
        ap.error('Install the optional dependency with python -m pip install optuna')
    toy = args.input is None
    mtpl = args.method == 'MTPL'
    defaults = [4., 256., 64.] if mtpl else [64., 1/16, 1/4]
    center = args.center or (defaults if toy else [1.]*3)
    init = (2 if mtpl else 3) if toy else (1 if mtpl else 2)
    if args.init is not None:
        init = args.init
    if not all(np.isfinite(v) and v > 0 for v in center):
        ap.error('Center penalties must be finite and positive')
    output = args.out / args.method / str(args.seed)
    if args.input and (output / 'best.mat').resolve() == args.input.resolve():
        ap.error('Choose an output directory separate from your input file')
    output.mkdir(parents=True, exist_ok=True)
    command = [args.octave, '-qf', '--eval', "addpath('bench'); tune_octave_run(getenv('MTPL_WORK'));"]
    with TemporaryDirectory() as tmp:
        work = Path(tmp)
        env = dict(os.environ, MTPL_WORK=tmp, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1')
        settings = dict(method=args.method, seed=float(args.seed), rank=float(args.rank),
                        init=float(init), outer=float(args.outer))

        def invoke(stage, **request):
            savemat(work / 'settings.mat', dict(settings, stage=stage, **request))
            subprocess.run(command, env=env, cwd=ROOT, check=True)

        if toy:
            invoke('split')
        tuning = work / 'inner.mat' if toy else args.input.resolve()

        def evaluate(stage, params):
            source = work / 'outer.mat' if toy and stage != 'search' else tuning
            start = perf_counter()
            invoke(stage, input=str(source), penalties=[float(params[n]) for n in NAMES],
                   warmSteps=float(params['warmSteps']))
            result = loadmat(work / 'metrics.mat')
            return dict(method=args.method, seed=args.seed, stage=stage, **params,
                        **{k: float(v.item()) for k, v in result.items() if not k.startswith('_')},
                        wall_s=perf_counter()-start)

        sampler = optuna.samplers.TPESampler(seed=args.seed, n_startup_trials=3)
        study = optuna.create_study(direction='minimize', sampler=sampler)
        fixed = dict(zip(NAMES, center), warmSteps=0)
        study.enqueue_trial(fixed)
        if args.warm_steps and args.trials > 1:
            study.enqueue_trial(dict(fixed, warmSteps=args.warm_steps))
        rows = []

        def objective(trial):
            params = {n: trial.suggest_float(n, v/64, v*64, log=True) for n, v in zip(NAMES, center)}
            params['warmSteps'] = trial.suggest_int('warmSteps', 0, args.warm_steps)
            row = evaluate('search', params)
            rows.append(dict(trial=trial.number, **row))
            return row['rmse']

        study.optimize(objective, n_trials=args.trials)
        write(output / 'trials.csv', rows)
        chosen = study.best_trial
        final = [dict(trial=chosen.number, **evaluate('selected', chosen.params))]
        if toy:
            controls = ['fixed', 'warm_only'] if args.warm_steps else ['fixed']
            for i, label in enumerate(controls[:args.trials]):
                final.append(dict(trial=i, **evaluate(label, study.trials[i].params)))
        else:
            np.testing.assert_allclose(final[0]['rmse'], chosen.value, rtol=1e-9)
        write(output / ('test.csv' if toy else 'validation.csv'), final)
        shutil.copyfile(work / 'best.mat', output / 'best.mat')
        print(f'Selected trial {chosen.number}, validation RMSE {chosen.value:.8g}. Output {output}')


if __name__ == '__main__':
    main()
