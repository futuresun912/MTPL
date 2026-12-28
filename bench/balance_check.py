"""Matched MMTPL starts before and after exact scalar balancing."""
import argparse
from pathlib import Path

import numpy as np

from fast_models import fit, queries
from paired_levels import Study, pool, voice_features
from repeated import load, partition
from tune import save


def balance(g, p, pair, part):
    """Minimize c*A_cost + B_cost/c with predictions fixed.

    Run after restricting the feasible model, since dropping one level
    changes the B penalty. Both MMTPL fusion norms are 1-homogeneous.
    """
    if g.method != 'MMTPL' or part not in ('full', 'global', 'local'):
        raise ValueError('Choose an MMTPL level')
    a, b = pair
    b = b.copy()
    if part == 'local':
        b[g.T:] += b[g.task]
        b[:g.T] = 0
    elif part == 'global':
        b[g.T:] = 0
    cost_a = p.factor*np.linalg.norm(a, axis=0).sum()
    cost_b = p.fusion*g.fusion_norm(g.dist(b))+p.l1*np.abs(b).sum()
    if min(cost_a, cost_b) <= 0:
        return (a.copy(), b), 1.
    scale = np.sqrt(cost_b/cost_a)
    if not np.isfinite(scale):
        raise FloatingPointError('Ill-conditioned factor scaling')
    return (a*scale, b/scale), float(scale)


def experiment(raw, name, seed):
    """Four fixed profiles per arm, identical data and predictions at entry."""
    x, y = partition(*raw, name, 'MMTPL', seed)
    if name == 'Parkinsons':
        train, val = voice_features(x[0], x[1], True)
        _, test = voice_features(x[0], x[2], True)
        x = train, val, test
    study = Study(x[0], y[0], name)
    g = study.g
    q = queries(g, x[1])
    winners, trace = {}, []
    for i, plan in enumerate(pool(name)[:4]):
        p = plan.params()
        base = study.initialize(plan)
        for part in ('full', 'local'):
            adjusted, factor = balance(g, p, base, part)
            for scaled, pair in enumerate((base, adjusted)):
                theta, h = fit(g, p, part, initial_pair=pair, rate=plan.rate)
                if not np.isfinite(h).all() or np.any(np.diff(h)>0):
                    raise ArithmeticError('Invalid objective trajectory')
                if scaled and h[0] > trace[-1]['initial']*(1+1e-12):
                    raise ArithmeticError('Balancing increased the starting objective')
                val = study.score(theta, q, y[1])['rmse']
                row = dict(dataset=name, seed=seed, part=part, scaled=scaled, trial=i,
                           scale=factor if scaled else 1., validation=val,
                           initial=h[0], final=h[-1], steps=len(h)-1, **vars(plan))
                trace.append(row)
                key = part, scaled
                if key not in winners or val < winners[key][0]['validation']:
                    winners[key] = row, theta
    query = queries(g, x[2])
    rows = [dict(**row, **study.score(theta, query, y[2])) for row, theta in winners.values()]
    return rows, trace


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('dataset', choices=('Computer', 'Parkinsons', 'WQ'))
    ap.add_argument('--cache', default='.cache')
    ap.add_argument('--seed', type=int, default=120270)
    ap.add_argument('--repeats', type=int, default=10)
    ap.add_argument('--out', type=Path, default=Path('results/balance'))
    args = ap.parse_args()
    if args.seed < 0 or args.repeats < 1:
        ap.error('Invalid seed range')
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / f'{args.dataset}_{args.seed}.csv'
    log = path.with_name(path.stem+'_trials.csv')
    if path.exists() or log.exists():
        ap.error('Use a fresh output folder')
    raw = load(args.dataset, args.cache)
    results, trace = [], []
    for seed in range(args.seed, args.seed+args.repeats):
        rows, trials = experiment(raw, args.dataset, seed)
        results.extend(rows)
        trace.extend(trials)
        save(log, trace)
        save(path, results)
        print(args.dataset, seed, flush=True)


if __name__ == '__main__':
    main()
