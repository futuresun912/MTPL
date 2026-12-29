"""Optional MMTPL study for the two full shared designs, using Optuna.

Each split keeps its original two validation candidates, adds the same
two with local residual slopes, then fits a fixed number of TPE proposals.
The test responses enter only after all three choices are frozen.

    python bench/tune_large.py --check
    python bench/tune_large.py SARCOS --seed 60270 --repeats 10 --extra 4
    python bench/tune_large.py RF1 --seed 70270 --repeats 10 --extra 4

Install Optuna separately. The optional kernels in REFINEMENT.md reduce
runtime. Search times are cumulative within a split, excluding setup
and test inference. Sample counts refer to shared rows, not targets.
"""
import argparse
import csv
from dataclasses import replace
import os
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree

from large import (evaluate, load, metrics, neighbors, overlap_diagnostic,
                   partition, plans, robust_inputs, train)
from large_neighbors import ProjectedIndex


def warmup(x, ys, edges, p, a, slopes, local, *, stabilize=False):
    """Estimate residual gradients along training graph edges.

    For each center solve a ridge regression of residual differences
    against feature differences. The intercept compensates the local
    slope so predictions at training centers match the ordinary start.
    The dual systems have size equal to the degree of each vertex.
    """
    i, j, w = edges
    g = csr_matrix((w, (i, j)), shape=(len(x), len(x)))
    g = g + g.T
    deg = np.diff(g.indptr)
    residual = np.stack(ys, axis=1) - x @ slopes.T
    # Tiny design differences can produce large derivatives. Optionally
    # floor local ridge scales at the median training edge length squared.
    floor = 0.
    if stabilize and len(i):
        length = np.empty(len(i))
        for pos in range(0,len(i),4096):
            block = slice(pos,pos+4096)
            delta = x[i[block],:-1]-x[j[block],:-1]
            length[block] = np.einsum('ij,ij->i',delta,delta)
        floor = np.median(length)
    for k in np.unique(deg[deg > 0]):
        ids = np.flatnonzero(deg == k)
        for pos in range(0, len(ids), 512):
            rows = ids[pos:pos+512]
            ix = g.indptr[rows, None] + np.arange(k)
            nb = g.indices[ix]
            z = x[rows, :-1]
            delta = x[nb, :-1] - z[:, None, :]
            diff = residual[nb] - residual[rows, None, :]
            # Use the smaller primal system for high-degree vertices.
            dual = k < z.shape[1]
            tr = delta.transpose(0, 2, 1)
            gram = delta @ tr if dual else tr @ delta
            reg = .05 * np.trace(gram, axis1=1, axis2=2) / k + 1e-6
            if stabilize:
                reg = .05 * np.maximum(np.trace(gram, axis1=1, axis2=2) / k, floor) + 1e-6
            diag = np.arange(gram.shape[1])
            gram[:, diag, diag] += reg[:, None]
            coef = np.linalg.solve(gram, diff if dual else tr @ diff)
            grad = p.local * (tr @ coef if dual else coef)
            local[:, rows, :-1] = grad.transpose(2, 0, 1) / a[:, None, :-1]
            local[:, rows, -1] -= np.einsum('nd,ndt->tn', z, grad) / a[:, -1, None]


    if stabilize:
        # Bound the initial correction to typical scales within each
        # response. A single outer observation cannot set the cutoff.
        # Rescale the intercept correction as well to preserve the initial
        # prediction at every training center. Fit the unmodified targets.
        for t in range(len(ys)):
            gradient = local[t,:,:-1]*a[t,:-1]
            change = np.einsum('ij,ij->i',gradient,x[:,:-1])
            energy = np.sqrt(np.einsum('ij,ij->i',gradient,gradient)+change**2)
            limit = np.quantile(energy,.90)
            ratio = np.minimum(1., limit/np.maximum(energy,1e-15))
            local[t,:,:-1] *= ratio[:,None]
            local[t,:,-1] += (1-ratio)*change/a[t,-1]


def stable_start(*args):
    warmup(*args,stabilize=True)


def stability_check(raw, seed):
    """A fixed-budget RF1 diagnostic. No search or test-set model choice."""
    xs,ys = partition(*raw,'RF1','MMTPL',seed)
    xs = robust_inputs(xs)
    x = xs[0][0]
    tree = cKDTree(x)
    edges = neighbors(x,x,True,tree)
    query = neighbors(x,xs[2][0],False,tree)
    means = [y.mean() for y in ys[0]]
    centered = [y-mu for y,mu in zip(ys[0],means)]
    p = plans('RF1')[1]
    rows = []
    for label,init in [('ridge',None),('slopes',warmup),('stable',stable_start)]:
        tic = perf_counter()
        model = train(x,centered,edges,p,warmup=init)
        elapsed = perf_counter()-tic
        pred = evaluate(model,query,means)
        h = model[-1]
        if not np.isfinite(h).all() or np.any(np.diff(h)>0):
            raise ArithmeticError('Invalid training trace')
        rows.append(dict(dataset='RF1',seed=seed,stage=label,**vars(p),fit_s=elapsed,
                         initial=h[0],final=h[-1],**metrics(ys[2],pred)))
    return rows


def search(name, seed, extra, x, ys, edges, query, targets, means, stable=False):
    """No test arrays in scope. Keep only models selected at stage boundaries."""
    import optuna

    sampler = optuna.samplers.TPESampler(seed=seed, n_startup_trials=4)
    study = optuna.create_study(direction='minimize', sampler=sampler)
    params = plans(name)
    fields = ('ridge', 'local', 'factor', 'fusion', 'l1')
    for warm in (False, True):
        for p in params:
            study.enqueue_trial(dict(warm=warm, **{k: getattr(p, k) for k in fields}))
    trials, selected = [], []
    best = np.inf
    start = perf_counter()
    for idx in range(4 + extra):
        trial = study.ask()
        warm = trial.suggest_categorical('warm', [False, True])
        p = replace(params[idx % 2] if idx < 4 else params[0],
                    ridge=trial.suggest_float('ridge', 1/64, 128., log=True),
                    local=trial.suggest_float('local', .05, 1.1),
                    factor=trial.suggest_float('factor', 1/64, 4., log=True),
                    fusion=trial.suggest_float('fusion', 1/512, 1., log=True),
                    l1=trial.suggest_float('l1', 1/2048, .25, log=True))
        tic = perf_counter()
        init = stable_start if stable else warmup
        model = train(x, ys, edges, p, warmup=init if warm else None)
        fit_s = perf_counter() - tic
        score = metrics(targets, evaluate(model, query, means))['rmse']
        h = model[-1]
        if not np.isfinite(score) or not np.all(np.diff(h) <= 0):
            raise FloatingPointError('Invalid validation score or training objective')
        study.tell(trial, float(score))
        stage = 'v2' if idx < 2 else 'warm' if idx < 4 else 'optuna'
        trials.append(dict(stage=stage, trial=idx, warm=int(warm), validation=score,
                           **vars(p), steps=len(h)-1, initial=h[0], final=h[-1],
                           fit_s=fit_s, elapsed_s=perf_counter()-start))
        if score < best:
            best, winner, saved = score, idx, model
        if idx in (1, 3, 3 + extra):
            selected.append((stage, winner, saved, perf_counter()-start))
        del model
    return trials, selected


def run(raw, name, seed, extra=4, stable=False):
    import optuna

    xs, ys = partition(*raw, name, 'MMTPL', seed)
    designs = [v[0] for v in xs]
    tic = perf_counter()
    if name == 'RF1':
        xs = robust_inputs(xs)
    x = xs[0][0]
    tree = ProjectedIndex(x) if name == 'SARCOS' else cKDTree(x)
    edges = neighbors(x, x, True, tree)
    query = neighbors(x, xs[1][0], False, tree)
    means = [y.mean() for y in ys[0]]
    centered = [y-mu for y, mu in zip(ys[0], means)]
    setup_s = perf_counter() - tic
    trials, chosen = search(name, seed, extra, x, centered, edges, query, ys[1], means, stable)
    test = neighbors(x, xs[2][0], False, tree)
    info = dict(method='MMTPL', dataset=name, seed=seed, setup_s=setup_s,
                n_train=len(x), n_val=len(xs[1][0]), n_test=len(xs[2][0]),
                native=int(bool(os.environ.get('MTPL_LARGE_LIB'))),
                optuna_version=optuna.__version__)
    if stable:
        info.update(stabilized=1)
    rows, measured = [], {}
    for stage, winner, model, duration in chosen:
        if winner not in measured:
            pred = evaluate(model, test, means)
            measured[winner] = metrics(ys[2], pred)
            if name == 'SARCOS':
                measured[winner].update(overlap_diagnostic(designs, ys[2], pred))
        rows.append(dict(info, **dict(trials[winner], stage=stage), **measured[winner],
                         search_s=duration))
    return rows, [dict(info, **t) for t in trials]


def check():
    """Perturb only held-out labels, verify all validation trials and choices."""
    rng = np.random.default_rng(20)
    x = rng.normal(size=(40, 6))
    y = x @ rng.normal(size=(6, 3)) + rng.normal(size=(40, 3))
    # The star covers both primal and dual solves, including a zero edge.
    design = np.column_stack([x, np.ones(len(x))])
    design[1] = design[0]
    e = np.arange(1, len(x))
    edges = np.zeros_like(e), e, np.ones(len(e))
    p = replace(plans('RF1')[1], outer=0)
    def center_prediction(callback):
        a, shared, local, _ = train(design, list(y.T), edges, p, warmup=callback)
        return np.einsum('nd,tnd->tn', design, a[:, None] * (shared[:, None] + local))
    for callback in (warmup,stable_start):
        np.testing.assert_allclose(center_prediction(None), center_prediction(callback), atol=1e-10)
    seed = 49
    test = np.random.default_rng(seed).permutation(len(x))[round(.9*len(x)):]
    for name in ('RF1', 'SARCOS'):
        def experiment(values):
            return run(([x] * 3, list(values.T)), name, seed, 2)
        rows, trials = experiment(y)
        guarded,_ = run(([x]*3,list(y.T)),name,seed,1,True)
        assert guarded[0]['validation']==rows[0]['validation']
        altered = y.copy()
        altered[test] += 100.
        other, history = experiment(altered)
        for a, b in zip(trials, history, strict=True):
            for key in ('trial', 'warm', 'validation', 'ridge', 'local', 'factor',
                        'fusion', 'l1', 'initial', 'final'):
                np.testing.assert_allclose(a[key], b[key], rtol=1e-11)
        for r, s, k in zip(rows, other, (2, 4, 6), strict=True):
            assert r['trial'] == s['trial'] == np.argmin([q['validation'] for q in trials[:k]])
            assert s['rmse'] > r['rmse'] + 80
    print('Both shared designs passed validation and test-label isolation checks.')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('name', nargs='?', choices=('SARCOS', 'RF1'))
    ap.add_argument('--cache', default='.cache')
    ap.add_argument('--seed', type=int, default=60270)
    ap.add_argument('--repeats', type=int, default=10)
    ap.add_argument('--extra', type=int, default=4, help='TPE trials after four fixed starts')
    ap.add_argument('--out', type=Path, default=Path('results/tuning'))
    ap.add_argument('--overwrite', action='store_true', help='Replace earlier logs for this seed')
    ap.add_argument('--stable', action='store_true',
                    help='Use stabilized slopes for all local warm candidates')
    ap.add_argument('--stability-check',action='store_true',
                    help='RF1 only. Compare three fixed starts at identical penalties')
    ap.add_argument('--check', action='store_true')
    a = ap.parse_args()
    if not a.stability_check or a.check:
        import optuna
        optuna.logging.set_verbosity(optuna.logging.WARNING)
    if a.check:
        check()
        return
    if not a.name or a.repeats < 1 or a.extra < 1 or not 0 <= a.seed <= 2**32-a.repeats:
        ap.error('Need a dataset, valid seed range, and positive repeats and extra trials')
    a.out.mkdir(parents=True, exist_ok=True)
    if a.stability_check:
        if a.name!='RF1':
            ap.error('--stability-check is defined only for RF1')
        path = a.out / f'RF1_stability_{a.seed}.csv'
        raw = load('RF1',a.cache)
        with path.open('w' if a.overwrite else 'x',newline='') as f:
            for seed in range(a.seed,a.seed+a.repeats):
                rows = stability_check(raw,seed)
                if seed==a.seed:
                    writer = csv.DictWriter(f,fieldnames=rows[0])
                    writer.writeheader()
                writer.writerows(rows)
                f.flush()
                print(seed,flush=True)
        return
    stem = ('MMTPL_stable_' if a.stable else 'MMTPL_') + f'{a.name}_{a.seed}'
    output, trace = a.out / (stem+'.csv'), a.out / (stem+'_trials.csv')
    if not a.overwrite and (output.exists() or trace.exists()):
        ap.error('Existing study logs. Choose another --out or use --overwrite to replace them.')
    raw = load('SARCOS_full' if a.name == 'SARCOS' else a.name, a.cache)
    mode = 'w' if a.overwrite else 'x'
    with output.open(mode, newline='') as summary, trace.open(mode, newline='') as log:
        for seed in range(a.seed, a.seed+a.repeats):
            rows, trials = run(raw, a.name, seed, a.extra, a.stable)
            if seed == a.seed:
                result = csv.DictWriter(summary, fieldnames=rows[0].keys())
                history = csv.DictWriter(log, fieldnames=trials[0].keys())
                result.writeheader()
                history.writeheader()
            history.writerows(trials)
            result.writerows(rows)
            log.flush()
            summary.flush()
            print(a.name, seed, [r['trial'] for r in rows], rows[-1]['setup_s'],
                  rows[-1]['search_s'], flush=True)


if __name__ == '__main__':
    main()
