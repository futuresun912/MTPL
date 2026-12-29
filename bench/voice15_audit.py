"""Verify both validation policies and the support budget. See voice15.md."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from audit_tuning import check, read
from audit_voice12 import ERRORS, POLICIES, summarize
from audit_voice13 import verify_table
from slope_search import fields
import voice15 as v


def validate(scores, trace, version, seed, batch, counts):
    n, nv, nt = counts
    check(n+nv+nt == 5875 and min(counts) > 0, 'Sizes')
    ids = v.SHORT[version]
    profiles = list(v.grid(v.NAME))
    check(len(trace) == len(ids)*len(v.ARMS), 'Trial coverage')
    index, winners, bounds = {}, {}, {}
    for j, row in enumerate(trace):
        i, a = divmod(j, len(v.ARMS))
        arm = v.ARMS[a]
        expected = dict(version=version, seed=seed, trial=i, arm=arm, n_train=n, n_val=nv,
                        profile=ids[i], **fields(profiles[ids[i]]))
        check(all(row[k] == str(val) for k, val in expected.items()), 'Profile')
        check(0 <= float(row['validation']) < np.inf, 'Validation score')
        index[arm, i] = row
        if arm not in winners or float(row['validation']) < float(index[arm, winners[arm]]['validation']):
            winners[arm] = i
        if arm in ('global', 'dense', 'dense_local'):
            check(not any(row[k] for k in ('bound', 'loss', 'accepted', 'slots',
                                           'effective_zeros', 'local_nnz')), 'Dense metadata')
            continue
        local = arm in ('local', 'v14_local')
        slots, zeros, kept = (int(row[k]) for k in ('slots', 'effective_zeros', 'local_nnz'))
        bound, loss = float(row['bound']), float(row['loss'])
        check(0 <= loss <= bound < np.inf and bounds.setdefault((i, local), bound) == bound,
              'Objective bound')
        check(0 <= zeros <= 16*n and 0 <= kept <= 16*n
              and slots == n+kept+(0 if local else 42*17)
              and (not local or zeros >= 16*n-kept), 'Support accounting')
        if row['accepted'] == '1':
            check(slots <= 3*n and zeros >= 2*n, 'Sparse budget')
        else:
            check(row['accepted'] == '0' and loss == bound, 'Dense fallback')
        if batch == 'row' and arm == 'full':
            check(dict(row, arm='unshrunk') == index['unshrunk', i], 'Unexpected attenuation')

    seen = {(r['policy'], r['arm']): r for r in scores}
    check(len(seen) == len(scores) == len(v.ARMS)*len(POLICIES), 'Selection coverage')
    check(len({r['undefined'] for r in scores}) == 1, 'Metric coverage')
    for policy in POLICIES:
        for arm in v.ARMS:
            score = seen[policy, arm]
            i = winners[arm if policy == 'independent' else 'full']
            check(all(score[k] == value for k, value in index[arm, i].items()), 'Winner')
            check(int(score['n_test']) == nt and 0 <= int(score['undefined']) < 42
                  and all(0 <= float(score[k]) < np.inf for k in ERRORS), 'Metrics')
            if i == winners[arm]:
                check(all(score[k] == seen['independent', arm][k] for k in ERRORS), 'Rescore')
            if batch == 'row' and arm == 'full':
                check(dict(score, arm='unshrunk') == seen[policy, 'unshrunk'], 'Row ablation')
    return seen


def split_record(label, seed, times, days, y):
    grouped = label == 'day'
    record = v.voice_days._record('grouped' if grouped else label, seed, times, days)
    folds = list(v.voice_days._indices(days, seed, grouped))
    variances = np.array([values[test].var(ddof=1)
                          for values, (_, _, test) in zip(y, folds, strict=True)])
    valid = variances > 1e-15
    task = np.where(valid, variances, np.inf).argmin()
    return dict(record, undefined=int((~valid).sum()), min_variance=variances[task],
                min_subject=int(task)+1, min_rows=len(folds[task][2]))


def audit(folder, cache, replay):
    if replay:
        raw = v.voice_prior.transform(v.load(v.NAME, cache))
        times, days = v.voice_days._times(cache), v.voice_days.load_days(cache)
        records = [split_record(label, s, times, days, raw[1])
                   for label, (first, count) in v.BATCHES.items() for s in range(first, first+count)]
        verify_table(folder/'splits.csv', records)
    splits = read(folder/'splits.csv')
    index = {int(r['seed']): r for r in splits}
    check(len(index) == len(splits) == sum(n for _, n in v.BATCHES.values()), 'Split count')
    output = []
    for version in v.VERSIONS:
        for label, (first, count) in v.BATCHES.items():
            block = {}
            for seed in range(first, first+count):
                record = index[seed]
                counts = tuple(int(record[k]) for k in ('train', 'validation', 'test'))
                if label == 'day':
                    check(record['batch'] == 'grouped' and int(record['min_test_days']) >= 2
                          and not any(int(record[k]) for k in record if '_in_' in k), 'Day overlap')
                else:
                    check(record['batch'] == 'row' and counts == (4111, 1174, 590), 'Row protocol')
                dest = folder/f'{version}_{seed}.csv'
                log = dest.with_name(dest.stem+'_trials.csv')
                tests, trace = read(dest), read(log)
                result = validate(tests, trace, version, seed, label, counts)
                check(record['undefined'] == tests[0]['undefined'] and
                      1e-15 < float(record['min_variance']) < np.inf and
                      1 <= int(record['min_subject']) <= 42 and 2 <= int(record['min_rows']) <= counts[2],
                      'Subject coverage and variance')
                if replay and seed == first:
                    new, history = v.run(raw, seed, version, days if label == 'day' else None)
                    verify_table(dest, new)
                    verify_table(log, history)
                block.update({(seed, *key): value for key, value in result.items()})
            output.extend(summarize(block, version, label, arms=v.ARMS))
    verify_table(folder/'summary.csv', output)
    print('Verified', len(index)*len(v.VERSIONS), 'studies and', len(output), 'comparisons.')


def check_small():
    from unittest.mock import patch
    rng = np.random.default_rng(15)
    x = [np.exp(rng.normal(size=(n, 16))) for n in (48, 52, 56)]
    y = [rng.normal(size=len(rows)) for rows in x]
    data = v.voice_prior.transform((x, y))
    days = [np.arange(len(rows))//2 for rows in x]
    for version in v.VERSIONS:
        xx, yy = v.voice_days.grouped(data, 373, days)
        mod = v.voice9 if version == 'metric' else v.voice_prior
        study, _ = mod.prepare(xx[0], yy[0], xx[1])
        p = next(v.grid(v.NAME))
        capture = {}
        old = v.voice14.models(study, p, {}, version, capture=capture)
        new = v.models(study, p, {}, version, shrink=True)
        for key, prior in [('dense', 'dense'), ('dense_local', 'dense_local'), ('global', 'global'),
                           ('v14', 'full'), ('v14_local', 'local')]:
            np.testing.assert_array_equal(new[key][0], old[prior][0])
            check(new[key][1] == old[prior][1], 'Changed control')
        alone = v.models(study, p, {}, version, shrink=True, full_only=True)
        np.testing.assert_array_equal(new['full'][0], alone['full'][0])
        a, b = capture['full']
        u, z, loss, ok = v.project(study.g, p.plan.params(), 'full', a, b, 0., shrink=True)
        check(not ok and u is a and z is b and loss == 0., 'Dense fallback')
        with patch.dict(v.SHORT, {version: (0, 1)}):
            _, before = v.run(data, 373, version, days)
            for target in yy[2]:
                target += 100.
            with patch.object(v.voice_days, 'grouped', return_value=(xx, yy)):
                _, after = v.run(data, 373, version, days)
            check(before == after, 'Test labels reached validation')
    print('Control parity, restricted fit, fallback and test isolation passed.')


if __name__ == '__main__':
    ap = ArgumentParser(description=__doc__)
    ap.add_argument('--out', type=Path, default=Path('results/voice15'))
    ap.add_argument('--cache', default='.cache')
    ap.add_argument('--replay', action='store_true')
    ap.add_argument('--check', action='store_true')
    args = ap.parse_args()
    if args.check:
        check_small()
    else:
        audit(args.out, args.cache, args.replay)
