"""Audit validation winners, restrictions and sparse Parkinsons representations."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

import packed13
import voice13
from audit_tuning import check, read
from audit_voice12 import ERRORS, POLICIES, summarize
from audit_voice13 import verify_table
from fast_models import native_predict, parameters
from slope_search import fields
from voice14 import (ARMS, BATCHES, NAME, SHORT, VERSIONS, compress, grid, grouped, load,
                     load_days, models, partition, queries, run, voice9, voice_prior)


def validate(tests, trace, version, seed, ids, counts):
    n, nv, nt = counts
    check(n+nv+nt == 5875 and min(counts) > 0, 'Invalid split')
    profiles = list(grid(NAME))
    check(len(trace) == len(ids)*len(ARMS), 'Trial count')
    for j, r in enumerate(trace):
        i, a = divmod(j, len(ARMS))
        expected = dict(version=version, seed=seed, n_train=n, n_val=nv,
                        profile=ids[i], trial=i, arm=ARMS[a], **fields(profiles[ids[i]]))
        check(all(r[k] == str(v) for k, v in expected.items()) and
              0 <= float(r['validation']) < np.inf, 'Invalid trial')
        if r['arm'] not in ('uncentered', 'full', 'local'):
            check(all(r[k] == '' for k in ('accepted', 'slots', 'bound', 'loss',
                  'effective_zeros', 'local_nnz')), 'Unexpected diagnostics')
            continue
        special = r['arm'] == 'local'
        bound, loss = float(r['bound']), float(r['loss'])
        slots, nnz, zeros = (int(r[k]) for k in ('slots', 'local_nnz', 'effective_zeros'))
        check(0 <= loss <= bound < np.inf and r['accepted'] in ('0', '1')
              and slots == n+nnz+(0 if special else 42*17)
              and 0 <= nnz <= 16*n and 0 <= zeros <= 16*n, 'Invalid sparse fit')
        if special:
            check(zeros >= 16*n-nnz, 'Invalid local slopes')
        if r['accepted'] == '1':
            check(zeros >= 2*n and slots <= 3*n, 'Budget exceeded')
        else:
            check(loss == bound, 'Fallback mismatch')
    winners = {arm: min((r for r in trace if r['arm'] == arm),
                        key=lambda r: float(r['validation'])) for arm in ARMS}
    index = {(r['arm'], r['trial']): r for r in trace}
    selected = {(r['policy'], r['arm']): r for r in tests}
    check(len(tests) == len(selected) == len(ARMS)*len(POLICIES), 'Selection count')
    check(len({r['undefined'] for r in tests}) == 1, 'Different coverage')
    for arm in ARMS:
        for policy in POLICIES:
            r = selected[policy, arm]
            best = winners[arm if policy == 'independent' else 'full']
            row = index[arm, best['trial']]
            check(all(r[k] == v for k, v in row.items()), 'Validation winner')
            check(int(r['n_test']) == nt and 0 <= int(r['undefined']) < 42
                  and all(0 <= float(r[k]) < np.inf for k in ERRORS), 'Invalid test metric')
            if best['trial'] == winners[arm]['trial']:
                check(all(r[k] == selected['independent', arm][k] for k in ERRORS),
                      'Inconsistent repeated test')
    return selected


def replay(raw, version, seed, days, winner, subjects):
    x, y = (partition(*raw, NAME, 'MMTPL', seed) if days is None
            else grouped(raw, seed, days))
    mod = voice9 if version == 'metric' else voice_prior
    study, val = mod.prepare(x[0], y[0], x[1])
    extra = (y[0],) if version == 'metric' else ()
    _, test = mod.acoustic_coordinates(x[0], x[2], *extra)
    g, p = study.g, list(grid(NAME))[int(winner['profile'])]
    q, out = queries(g, test), {}
    theta, log = models(study, p, {}, version, full_only=True, capture=out)['full']
    check(all(winner[k] == str(v) for k, v in log.items()), 'Diagnostics changed')
    check(float(winner['validation']) == study.score(theta, queries(g, val), y[1])['rmse'],
          'Validation changed')
    check(all(float(winner[k]) == v for k, v in study.score(theta, q, y[2]).items()),
          'Test changed')
    n = np.array(list(map(len, y[2])))
    err = native_predict(theta, q)+np.repeat(study.mu, n)-np.concatenate(y[2])
    for j, (e, target) in enumerate(zip(np.split(err, n.cumsum()[:-1]), y[2], strict=True)):
        subjects.append(dict(version=version, seed=seed, task=j, n=len(e),
                             variance=target.var(ddof=1), mse=np.mean(e*e), mae=np.mean(abs(e))))
    a, b, dense, packed = packed13.verify(*out['full'])
    new = parameters(g, a, b)
    check(theta.tobytes() == new.tobytes() and
          native_predict(theta, q).tobytes() == native_predict(new, q).tobytes(),
          'Round trip changed predictions')
    return dict(version=version, seed=seed, profile=winner['profile'],
                dense_bytes=dense, packed_bytes=packed, predictions=len(q[0]), identical=1)


def diagnostics(folder, selected, subjects, storage):
    """Retain the original task NMSE and a separate ratio of weighted sums."""
    if subjects:
        verify_table(folder/'tasks.csv', subjects)
        verify_table(folder/'storage.csv', storage)
    tasks, sizes = read(folder/'tasks.csv'), read(folder/'storage.csv')
    check(len(tasks) == 42*len(selected) and len(sizes) == len(selected), 'Replay coverage')
    output, matched = [], {}
    for i, ((version, seed), r) in enumerate(selected.items()):
        block = tasks[42*i:42*(i+1)]
        record = sizes[i]
        check(all(a['version'] == version and int(a['seed']) == seed for a in block+[record])
              and [int(a['task']) for a in block] == list(range(42)), 'Replay keys')
        n = np.array([int(a['n']) for a in block])
        var, mse, mae = [np.array([float(a[k]) for a in block]) for k in ('variance','mse','mae')]
        check(np.all(n > 1) and np.all(var >= 0) and np.isfinite(var).all()
              and np.all(mae >= 0) and np.all(mae**2 <= mse+1e-10)
              and matched.setdefault(seed, (n.tolist(), var.tolist())) == (n.tolist(), var.tolist()),
              'Subject coverage or variance')
        check(int(record['predictions']) == n.sum() == int(r['n_test'])
              and record['profile'] == r['profile'] and record['identical'] == '1'
              and min(int(record[k]) for k in ('packed_bytes', 'dense_bytes')) > 0, 'Storage record')
        ok = var > 1e-15
        contribution = n[ok]*mse[ok]/(n[ok].sum()*var[ok])
        for k, value in dict(rmse=np.average(np.sqrt(mse), weights=n),
                             mae=np.average(mae, weights=n), nmse=contribution.sum(),
                             undefined=(~ok).sum()).items():
            check(np.isclose(value, float(r[k]), atol=1e-11, rtol=1e-10), 'Subject '+k)
        output.append(dict(version=version, seed=seed, pooled=(n@mse)/(n@var),
                           min_variance=min(var[ok]), max_contribution=max(contribution)))
    verify_table(folder/'diagnostics.csv', output)


def audit(folder, cache, refit, exhaustive):
    days_path = folder.parent/'days'/'splits.csv'
    records = {int(r['seed']): r for r in read(days_path)}
    summary, storage, subjects, winners = [], [], [], {}
    if refit:
        raw = voice_prior.transform(load(NAME, cache))
        days = load_days(cache)
    for version in VERSIONS:
        for batch, (base, count) in BATCHES.items():
            rows = {}
            for seed in range(base, base+count):
                stem = f'{version}_{seed}'
                tests = read(folder/(stem+'.csv'))
                trace = read(folder/(stem+'_trials.csv'))
                ids = list(range(14)) if exhaustive else SHORT[version]
                counts = (4111, 1174, 590)
                if batch != 'stress':
                    split = records[seed]
                    check(split['batch'] == ('grouped' if batch == 'day' else 'v14'),
                          'Incorrect split')
                    counts = tuple(int(split[k]) for k in ('train', 'validation', 'test'))
                    if batch == 'day':
                        check(not any(int(split[k]) for k in split if '_in_' in k)
                              and int(split['min_test_days']) >= 2, 'Day overlap')
                selected = validate(tests, trace, version, seed, ids, counts)
                rows.update({(seed, *k): v for k, v in selected.items()})
                winners[version, seed] = selected['independent', 'full']
                if refit:
                    storage.append(replay(raw, version, seed, days if batch == 'day' else None,
                                          winners[version, seed], subjects))
            summary.extend(summarize(rows, version, batch, arms=ARMS))
    diagnostics(folder, winners, subjects, storage)
    verify_table(folder/'summary.csv', summary)
    print('Verified 162 voice studies, both selection policies and 216 comparisons.')


def check_small():
    from unittest.mock import patch
    rng = np.random.default_rng(14)
    x = [np.exp(rng.normal(size=(n, 16))) for n in (48, 52, 56)]
    y = [rng.normal(size=len(u)) for u in x]
    data = voice_prior.transform((x, y))
    for version in VERSIONS:
        seed = 745
        xx, yy = partition(*data, NAME, 'MMTPL', seed)
        mod = voice9 if version == 'metric' else voice_prior
        s, val = mod.prepare(xx[0], yy[0], xx[1])
        p = next(grid(NAME))
        capture = {}
        result = models(s, p, {}, version, capture=capture)
        baseline = voice13.models(s, p, {}, version)
        for new, old in [('dense','v12'), ('dense_local','v12_local'),
                         ('v13','full'), ('global','global')]:
            np.testing.assert_array_equal(result[new][0], baseline[old][0])
        np.testing.assert_array_equal(result['full'][0],
            models(s, p, {}, version, full_only=True)['full'][0])
        a, b = capture['full']
        check(not capture['local'][1][:s.g.T].any(), 'Local restriction failed')
        aa, bb, value, ok = compress(s.g, p.plan.params(), 'full', a, b, 0.)
        check(not ok and aa is a and bb is b and value == 0., 'Fallback failed')
        with patch.dict(SHORT, {version: (0, 1)}):
            _, before = run(data, seed, version)
            for target in yy[2]:
                target += 100.
            with patch('voice14.partition', return_value=(xx, yy)):
                _, after = run(data, seed, version)
            check(before == after, 'Test labels reached validation')
    print('Dense and sparse controls, local restrictions, fallback and test isolation passed.')


if __name__ == '__main__':
    ap = ArgumentParser(description=__doc__)
    ap.add_argument('--out', type=Path, default=Path('results/voice14'))
    ap.add_argument('--cache', default='.cache')
    ap.add_argument('--exhaustive', action='store_true')
    ap.add_argument('--replay', action='store_true')
    ap.add_argument('--check', action='store_true')
    opt = ap.parse_args()
    if opt.check:
        check_small()
    else:
        audit(opt.out, opt.cache, opt.replay, opt.exhaustive)
