"""Check sparse voice fits, replay fixed profiles and compare validation-only choices."""
from argparse import ArgumentParser
from math import isfinite
from pathlib import Path
from statistics import mean, median, stdev

import audit_voice12 as previous
from audit_controlled import files
from audit_tuning import check, read
from audit_voice11 import ERRORS, check_grid
from repeated import load
from residual_step import grid
from tune import save
from voice12 import NAME, voice_prior
from voice13 import ARMS, BASES, LOG, RUNS, STRESS, VERSIONS, models

ANALYZE = ('v12_local', 'v12', 'local', 'full')


def diagnostic(row, *, subjects=42):
    if row['arm'] not in ('full', 'local'):
        check(all(row[k] == '' for k in LOG), 'Unexpected control diagnostics')
        return
    # The v12 proposal, balance and unsparsified fit remain independently checkable.
    previous.diagnostic(row)
    d = {k: float(row[k]) for k in LOG}
    check(all(isfinite(x) and x >= 0 for x in d.values()), 'Invalid sparse diagnostic')
    check(d['sparse_loss'] <= d['final'], 'Invalid sparse objective bound')
    kept, total, removed, budget, zeros = (int(row[k]) for k in
                                          ('kept', 'total', 'pruned', 'limit', 'effective_zeros'))
    shared = subjects*17 if row['arm'] == 'full' else 0
    check(total == int(row['n_train'])*16 and budget in (0, total//2+shared, total//4+shared)
          and removed <= budget <= total-kept and zeros <= total,
          'Invalid acoustic sparsity count')
    if budget == 0:
        check(d['sparse_loss'] == d['final'] and d['sparse_l1'] == d['dense_l1']
              and d['sparse_shared'] == d['shared'], 'Fallback changed the fit')
    if row['arm'] == 'local':
        check(d['sparse_shared'] == 0 and d['folded_l1'] == d['sparse_l1'] and
              zeros >= total-kept, 'Invalid local restriction')


def choose(validation):
    """Select each level separately from its two minima. Ties retain v12."""
    return tuple(new if validation[new] < validation[old] else old
                 for old, new in (('v12', 'full'), ('v12_local', 'local')))


def adaptive(rows, version, batch):
    """Two independent 28-profile decisions. Use no test scores to choose an arm."""
    seeds = sorted({seed for seed, _, _ in rows})
    picks, choices = [], []
    for seed in seeds:
        group = {a: rows[seed, 'independent', a] for a in ARMS}
        joint, local = choose({a: float(group[a]['validation']) for a in ANALYZE})
        picks.append(dict(group, adaptive_full=group[joint], adaptive_local=group[local]))
        choices.append(dict(version=version, seed=seed, stress=int(seed == STRESS),
                            joint=joint, local=local, joint_trial=group[joint]['trial'],
                            local_trial=group[local]['trial'],
                            joint_validation=group[joint]['validation'],
                            local_validation=group[local]['validation']))
    n_full = sum(r['joint'] == 'full' for r in choices)
    n_local = sum(r['local'] == 'local' for r in choices)
    out = []
    for metric in ERRORS:
        def values(key):
            return [float(p[key][metric]) for p in picks]
        current = values('adaptive_full')
        both = sum(x < min(y, z) for x, y, z in
                   zip(current, values('adaptive_local'), values('global'), strict=True))
        for arm in ('adaptive_local', 'v12', 'v12_local'):
            reference = values(arm)
            delta = [a-b for a, b in zip(current, reference, strict=True)]
            out.append(dict(version=version, batch=batch, metric=metric, control=arm,
                            n=len(seeds), n_full=n_full, n_local=n_local, mean=mean(current),
                            sd=stdev(current) if len(seeds) > 1 else '', median=median(current),
                            reference=mean(reference), delta=mean(delta), wins=sum(x < 0 for x in delta),
                            delta_sd=stdev(delta) if len(seeds) > 1 else '', both=both,
                            excluded=sum(int(p['adaptive_full']['undefined']) for p in picks)))
    return out, choices


def verify_table(path, expected):
    """Check derived rows when already present. Never silently replace stale evidence."""
    if path.exists():
        check(read(path) == [{k: str(v) for k, v in r.items()} for r in expected],
              f'Nonmatching rows in {path.name}')
    else:
        save(path, expected)


def main(folder, cache, bases, refit):
    profiles = list(grid(NAME))
    check(len(profiles) == 14, 'Expected fourteen profiles')
    data = voice_prior.transform(load(NAME, cache)) if refit else None
    summary, pooled, choices = [], [], []
    missing, selected, records = {}, {}, []
    for version in VERSIONS:
        fresh = {}
        for base in bases:
            stress = base == STRESS
            batch = 'stress' if stress else base
            stem = ('stress_' if stress else '')+f'{version}_{base}'
            tests, history = files(folder, stem)
            rows = check_grid(tests, history, version, base, profiles, missing, arms=ARMS,
                              columns_log=LOG, validate=diagnostic, runs=1 if stress else RUNS)
            if not stress:
                fresh.update(rows)
            summary.extend(previous.summarize(rows, version, batch, arms=ARMS))
            comparisons, selected_arms = adaptive(rows, version, batch)
            pooled.extend(comparisons)
            choices.extend(selected_arms)
            for seed in sorted({s for s, _, _ in rows}):
                group = {arm: rows[seed, 'at_full', arm] for arm in ARMS}
                selected[version, seed] = group
                if refit:
                    records.extend(previous.replay(data, version, seed, group, profiles,
                                                   fit_models=models, analyze=ANALYZE))
        if fresh:
            summary.extend(previous.summarize(fresh, version, 'fresh', arms=ARMS))
            pooled.extend(adaptive(fresh, version, 'fresh')[0])

    if refit:
        for base in bases:
            stop = base+(1 if base == STRESS else RUNS)
            verify_table(folder/f'tasks_{base}.csv', [r for r in records if base <= r['seed'] < stop])
    paths = [folder/f'tasks_{base}.csv' for base in bases]
    if any(p.exists() for p in paths) or (len(bases) > 1 and (folder/'diagnostics.csv').exists()):
        records = [r for p in paths for r in read(p)]
        groups = previous.subject_summary(records, selected, analyze=ANALYZE)
        if len(bases) > 1:
            verify_table(folder/'diagnostics.csv', groups)
    if len(bases) > 1:
        verify_table(folder/'summary.csv', summary)
        verify_table(folder/'adaptive.csv', pooled)
        verify_table(folder/'choices.csv', choices)
    print(f'Checked {len(selected)} paired five-arm profiles and {len(records)} subject rows.',
          'Replay passed.' if refit else '')


if __name__ == '__main__':
    ap = ArgumentParser(description=__doc__)
    ap.add_argument('folder', type=Path)
    ap.add_argument('--cache', default='.cache')
    ap.add_argument('--replay', action='store_true')
    ap.add_argument('--base', type=int, choices=(*BASES, STRESS))
    args = ap.parse_args()
    main(args.folder, args.cache, [args.base] if args.base else (*BASES, STRESS), args.replay)
