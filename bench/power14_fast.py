"""Fresh paired study of conservative task starts and short optimization."""
from argparse import ArgumentParser
from itertools import product
from pathlib import Path
from statistics import mean, median
from time import process_time_ns

import numpy as np

from power14 import (KEYS, NAMES, POWERS, SIZES, check, data, evaluate, history,
                     old, queries, read, save, sequence, split, train)

SEEDS = range(1460270, 1460280)


def compare(x, y, name, n, seed):
    g, val, truth, test, targets, means = split(x, y, name, seed, n)
    times = {}
    for mode in (('v13', 'short') if seed % 2 == 0 else ('short', 'v13')):
        tick = process_time_ns()
        if mode == 'v13':
            log, fits, _ = old.train(g, val, truth, means, name)
            prior = {p: min(range(4), key=lambda i: log[i, p]['val_200']) for p in POWERS}
        else:
            trace, chosen = train(g, val, truth, means, name, short_only=True, conservative=True)
        times[mode+'_ns'] = process_time_ns()-tick
    q = queries(g, test)
    rows = []
    for p in POWERS:
        candidates = [r for r in trace if r['p'] == p]
        _, j, score, theta = chosen[p, 'short']
        tag = candidates[j]
        rows.append(dict(dataset=name, ntrain=n, seed=seed, p=p, **times,
            assignment=tag['assignment'], prior_scores=tag['prior_scores'],
            old_choice=prior[p], old_scores=sequence(log[i,p]['val_200'] for i in range(4)),
            trial=j, validation=score, scores=sequence(r['short'] for r in candidates),
            weak=candidates[0]['history'], strong=candidates[1]['history'],
            **{'v13_'+k: v for k, v in evaluate(fits[prior[p],p], q, means, targets).items()},
            **evaluate(theta, q, means, targets)))
    return rows


def replay(folder, cache):
    for name in NAMES:
        x, y = data(name, cache)
        for n in SIZES:
            source = read(folder/f'{name}_{n}.csv')
            result = compare(x, y, name, n, SEEDS[0])
            for r, s in zip(source[:2], result, strict=True):
                check(all(str(v) == r[k] for k, v in s.items() if not k.endswith('_ns')),
                      'Replay mismatch')
            print(name, n, 'short replayed', flush=True)


def audit(folder):
    summary = []
    for name, n in product(NAMES, SIZES):
        block = read(folder/f'{name}_{n}.csv')
        check(len(block) == 2*len(SEEDS), 'Missing comparison')
        for seed in SEEDS:
            a, b = [r for r in block if int(r['seed']) == seed]
            check(all(a[k] == b[k] for k in ('assignment','prior_scores','v13_ns','short_ns')),
                  'Unmatched starts')
            tasks = 7 if name == 'SARCOS' else 8
            scores = np.array(a['prior_scores'].split(), float).reshape(3, tasks)
            pick = np.array(a['assignment'].split(), float)
            common = scores.mean(axis=1).argmin()
            check(np.isfinite(scores).all() and np.min(scores) >= 0 and pick.shape == (tasks,)
                  and np.all((pick == common) | (pick == scores.argmin(axis=0))),
                  'Invalid conservative choice')
            for p, r in zip(POWERS, (a, b), strict=True):
                check(r['dataset'] == name and int(r['ntrain']) == n and float(r['p']) == p,
                      'Study mismatch')
                for k, j, count in [('scores','trial',2), ('old_scores','old_choice',4)]:
                    scores = np.array(r[k].split(), float)
                    check(len(scores) == count and np.all(np.isfinite(scores) & (scores >= 0))
                          and int(r[j]) == scores.argmin(), 'Incorrect validation decision')
                check(float(r['validation']) == min(map(float, r['scores'].split())), 'Wrong cost')
                check(all(int(r[k]) > 0 for k in ('v13_ns','short_ns')), 'Bad timing')
                for k in ('weak','strong'):
                    history(r[k], 5)
        for p, k in product(POWERS, KEYS):
            rows = [r for r in block if float(r['p']) == p]
            old_values = [float(r['v13_'+k]) for r in rows]
            new = [float(r[k]) for r in rows]
            check(all(0 <= x < np.inf for x in old_values+new), 'Invalid metric')
            summary.append(dict(dataset=name, ntrain=n, p=p, metric=k, n=len(rows),
                 v13=mean(old_values), short=mean(new), delta=mean(new)-mean(old_values),
                 wins=sum(b < a for a, b in zip(old_values, new, strict=True)),
                 v13_s=median(int(r['v13_ns']) for r in rows)/1e9,
                 short_s=median(int(r['short_ns']) for r in rows)/1e9))
    path = folder/'summary.csv'
    if path.exists():
        check(read(path) == [{k: str(v) for k, v in r.items()} for r in summary], 'Summary mismatch')
    else:
        save(path, summary)
    print('Verified short fits, validation minima and timings.')


if __name__ == '__main__':
    ap = ArgumentParser(description=__doc__)
    ap.add_argument('--cache', default='.cache')
    ap.add_argument('--out', type=Path, default=Path('results/power/fast14'))
    action = ap.add_mutually_exclusive_group()
    action.add_argument('--audit', action='store_true')
    action.add_argument('--replay', action='store_true')
    ap.add_argument('--dataset', choices=NAMES, nargs='+', default=NAMES)
    ap.add_argument('--size', type=int, choices=SIZES, nargs='+', default=SIZES)
    args = ap.parse_args()
    if args.audit:
        audit(args.out)
    elif args.replay:
        replay(args.out, args.cache)
    else:
        args.out.mkdir(parents=True, exist_ok=True)
        for dataset in args.dataset:
            x, y = data(dataset, args.cache)
            compare(x, y, dataset, 100, 1460269)
            for size in args.size:
                path = args.out/f'{dataset}_{size}.csv'
                if path.exists():
                    ap.error('Choose a fresh output directory')
                save(path, [r for seed in SEEDS for r in compare(x, y, dataset, size, seed)])
                print(dataset, size, flush=True)
