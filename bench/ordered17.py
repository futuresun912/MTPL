"""Test transfer of RF1 interpolation rules to the v16 file-order windows."""
from argparse import ArgumentParser
from pathlib import Path
from statistics import mean

import numpy as np

import damping16
import river17
from audit_tuning import check, read
from fast_models import native_predict, queries
from half_pair import prepare
from ordered16 import aggregate, by_gauge, strings
from tune import save

ARMS = (*damping16.ARMS, 'level16', 'adaptive17', 'guard17')
ENDPOINTS = ('rmse', 'nmse', 'mae')


def windows():
    seen = set()
    for batch in damping16.BATCHES:
        for i in range(8):
            tr, va, te = damping16.window_ids(9125, batch, i)
            check(tr.max()+120 < va.min() and va.max()+120 < te.min()
                  and not seen.intersection(te), 'Overlapping windows')
            seen.update(te)
            meta = dict(batch=batch, window=i, start=int(te[0]), end=int(te[-1]+1))
            yield meta, tr, va, te
    check(len(seen) == 4480, 'Unexpected window coverage')


def run(x, y):
    check(len(x) == len(y) == 9125, 'Expected the full RF1 source in file order')
    results, gauges = [], []
    for meta, tr, va, te in windows():
        g, val, truth, test, _, means = prepare(x, y, 'RF1', tr, va, te)
        fitted = river17.fit(g, val, truth, means, x[tr, :8], x[va, :8])
        delta = damping16.calibrate(x[tr], y[tr], x[va], y[va])
        now = x[te, :8]
        outputs = damping16.predict(delta, x[te])
        outputs['level16'] = native_predict(fitted.theta, queries(g, test)).reshape(8, -1).T + means
        raw = fitted.predict(test[0], now)
        outputs['adaptive17'] = raw
        outputs['guard17'] = fitted.protect(raw, now)
        common = dict(**meta, constant_validation=int((y[va].var(axis=0, ddof=1) <= 1e-15).sum()))
        for arm in ARMS:
            parts = list(by_gauge(arm, outputs[arm], y[te]))
            n = np.count_nonzero(outputs[arm] != raw) if arm == 'guard17' else ''
            results.append(dict(**common, arm=arm, changed=n, **aggregate(parts)))
            gauges.extend(dict(**common, **row) for row in parts)
    return results, gauges


def summarize(results):
    for a in ARMS:
        for metric in ENDPOINTS:
            v = [float(r[metric]) for r in results if r['arm'] == a]
            z = dict(arm=a, metric=metric, windows=len(v), avg=mean(v))
            for b in ('level16', 'range', 'persistence'):
                ref = [float(r[metric]) for r in results if r['arm'] == b]
                z['wins_vs_'+b] = sum(t < u for t, u in zip(v, ref, strict=True))
            yield z


def audit(results, gauges, summary):
    check(len(results) == len(ARMS)*24 and len(gauges) == 8*len(results), 'Missing records')
    for j, (meta, _, _, te) in enumerate(windows()):
        pos = j*len(ARMS)
        count = int(results[pos]['constant_validation'])
        check(0 <= count <= 8, 'Invalid validation coverage')
        for i, arm in enumerate(ARMS, pos):
            row = results[i]
            parts = gauges[8*i:8*i+8]
            keys = dict(**meta, constant_validation=count, arm=arm)
            check(all(all(r[k] == str(v) for k, v in keys.items()) for r in [row, *parts])
                  and [int(r['gauge']) for r in parts] == list(range(8)), 'Invalid index')
            check(all(r['variance'] == gauges[8*pos+k]['variance'] for k, r in enumerate(parts)),
                  'Inconsistent test variances')
            check(all(row[k] == str(v) for k, v in aggregate(parts).items()), 'Invalid scores')
            if arm == 'guard17':
                check(0 <= int(row['changed']) <= 8*len(te), 'Invalid guard count')
            else:
                check(not row['changed'], 'Unexpected guard count')
    check(strings(summarize(results)) == summary, 'Inconsistent summary')
    print('Checked 24 file-order windows and seven matched predictors')


if __name__ == '__main__':
    p = ArgumentParser(description=__doc__)
    p.add_argument('--cache', default='.cache')
    p.add_argument('--out', type=Path, default=Path('results/ordered17'))
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument('--run', action='store_true')
    group.add_argument('--audit', action='store_true')
    group.add_argument('--replay', action='store_true')
    args = p.parse_args()
    files = [args.out / (name+'.csv') for name in ('windows', 'gauges', 'summary')]
    if args.run:
        check(not any(f.exists() for f in files), 'Use a fresh output directory')
    if args.run or args.replay:
        results, gauges = run(*damping16.data('RF1', args.cache))
        tables = [results, gauges, list(summarize(results))]
        if args.run:
            args.out.mkdir(parents=True, exist_ok=True)
            for file, rows in zip(files, tables, strict=True):
                save(file, rows)
        else:
            check([strings(t) for t in tables] == [read(f) for f in files], 'Replay mismatch')
    audit(*(read(f) for f in files))
