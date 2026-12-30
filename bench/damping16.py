"""Exploratory damped RF1 increments after the main file-order study."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from ordered16 import (GAP, METRICS, SUITES, aggregate, by_gauge, check, data, forecast, read,
                       save, select, split, strings)

BATCHES = (*SUITES, 'extra')
ARMS = ('persistence', 'joint', 'range', 'calibrated')


def window_ids(length, batch, window):
    if batch in SUITES:
        return split(length, batch, window)
    check(batch == 'extra', 'Unknown split')
    test = split(length, 'original', window)[2][-160:]-465
    val = np.arange(test[0]-GAP-200, test[0]-GAP)
    tr = np.random.default_rng(1630270+window).choice(val[0]-GAP, 500, replace=False)
    return tr, val, test


def limited(x, change, sd):
    """A flat recent history gives zero correction, independently per gauge."""
    span = np.ptp(x.reshape(-1, 8, 8), axis=1)
    return change*np.minimum(1., 2*span/sd)


def coefficient(cross, energy):
    return np.clip(np.divide(cross, energy, out=np.zeros_like(cross, dtype=float),
                             where=energy > 0), 0., 1.)


def calibrate(x, y, val, truth):
    selected = select(x, y, val, truth, controls=False)
    sd = np.maximum((y-x[:, :8]).std(axis=0), 1e-5)
    delta = limited(val, forecast(selected, val)['joint']-val[:, :8], sd)
    cross = (delta*(truth-val[:, :8])).sum(axis=0)
    energy = (delta**2).sum(axis=0)
    return selected, sd, cross, energy


def predict(model, x):
    selected, sd, cross, energy = model
    now = x[:, :8]
    base = forecast(selected, x)['joint']
    bound = limited(x, base-now, sd)
    return dict(persistence=now, joint=base, range=now+bound,
                calibrated=now+coefficient(cross, energy)*bound)


def run(x, y, batch, window):
    tr, va, te = window_ids(len(x), batch, window)
    model = calibrate(x[tr], y[tr], x[va], y[va])
    _, sd, cross, energy = model
    alpha = coefficient(cross, energy)
    for arm, pred in predict(model, x[te]).items():
        for k, r in enumerate(by_gauge(arm, pred, y[te])):
            yield dict(batch=batch, window=window, start=te[0], end=te[-1]+1,
                       sd=sd[k], cross=cross[k], energy=energy[k], alpha=alpha[k], **r)


def experiment(folder, cache):
    path = folder/'damping.csv'
    folder.mkdir(parents=True, exist_ok=True)
    check(not path.exists(), 'Output exists')
    x, y = data('RF1', cache)
    rows = []
    for batch in BATCHES:
        for window in range(8):
            rows.extend(run(x, y, batch, window))
        print(batch, flush=True)
    save(path, rows)


def audit(folder, create=False, cache=None):
    rows = read(folder/'damping.csv')
    check(len(rows) == 24*32, 'Missing follow-up rows')
    original = {(r['suite'], int(r['window']), r['arm']): r for r in read(folder/'windows.csv')}
    if cache is not None:
        x, y = data('RF1', cache)
    blocks, summary = [], []
    for j, batch in enumerate(BATCHES):
        stats = []
        for i in range(8):
            tr, va, te = window_ids(9125, batch, i)
            check(len(np.unique(tr)) == 500 and tr.max()+GAP < va[0] and
                  len(va) == 200 and va[-1]+GAP < te[0], 'Window leakage')
            blocks.extend(te)
            start = (8*j+i)*32
            part = rows[start:start+32]
            if cache is not None and i == 0:
                check(part == strings(run(x, y, batch, i)), 'Damping replay mismatch')
            for m, r in enumerate(part):
                check(r['batch'] == batch and int(r['window']) == i and
                      int(r['start']) == te[0] and int(r['end']) == te[-1]+1 and
                      int(r['gauge']) == m % 8 and r['arm'] == ARMS[m//8],
                      'Mismatched damped study rows')
                fields = ('sd', 'cross', 'energy', 'alpha', 'variance')
                sd, cross, energy, a, var = [float(r[k]) for k in fields]
                check(all(r[k] == part[m % 8][k] for k in fields) and
                      np.isfinite([sd, cross, energy, a, var]).all() and sd > 0 and
                      energy >= 0 and a == coefficient(cross, energy), 'Invalid calibration')
            scores = {arm: aggregate(part[k*8:(k+1)*8]) for k, arm in enumerate(ARMS)}
            if batch in SUITES:
                for arm in ARMS[:2]:
                    ref = original[batch, i, arm]
                    check(all(float(ref[k]) == v for k, v in scores[arm].items()),
                          'Inconsistent with main study')
            stats.append(scores)
        for metric in METRICS:
            v = {a: np.array([s[a][metric] for s in stats]) for a in ARMS}
            for a in ARMS:
                summary.append(dict(batch=batch, metric=metric, arm=a, mean=v[a].mean(),
                                    median=np.median(v[a]), vs_joint=(v[a]-v['joint']).mean(),
                                    wins_joint=(v[a] < v['joint']).sum(),
                                    wins_persistence=(v[a] < v['persistence']).sum(),
                                    undefined_nmse=sum(s[a]['undefined'] for s in stats)))
    check(len(np.unique(blocks)) == 4480, 'Overlapping test blocks')
    path = folder/'damping_summary.csv'
    if create:
        check(not path.exists(), 'Summary exists')
        save(path, summary)
    check(read(path) == strings(summary), 'Damping summary mismatch')
    print('Checked attenuation, matching baselines and 24 disjoint test intervals')


def test():
    rng = np.random.default_rng(163)
    x = rng.normal(size=(60, 64))
    y = x[:, :8]+rng.normal(size=(60, 8))
    x[50:] = np.tile(x[50:, :8], (1, 8))
    model = calibrate(x[:30], y[:30], x[30:45], y[30:45])
    full = select(x[:30], y[:30], x[30:45], y[30:45])
    baseline = forecast(full, x[45:])['joint']
    output = predict(model, x[45:])
    np.testing.assert_array_equal(output['joint'], baseline)
    np.testing.assert_array_equal(output['calibrated'][5:], x[50:, :8])
    np.testing.assert_array_equal(coefficient(np.array([0., -1., .3, 2.]),
                                              np.array([0., 1., 1., 1.])), [0., 0., .3, 1.])
    now = x[45:, :8]
    for key in ('range', 'calibrated'):
        check(np.all(np.abs(output[key]-now) <= np.abs(baseline-now)+1e-12),
              'Amplified a correction')
    print('Checked direct prediction, zero variance and calibration bounds')


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('run', 'summarize', 'audit', 'replay', 'test'))
    parser.add_argument('--out', type=Path, default=Path('results/ordered16'))
    parser.add_argument('--cache', type=Path, default=Path('.cache'))
    args = parser.parse_args()
    if args.action == 'test':
        test()
    elif args.action == 'run':
        experiment(args.out, args.cache)
    else:
        audit(args.out, args.action == 'summarize', args.cache if args.action == 'replay' else None)
