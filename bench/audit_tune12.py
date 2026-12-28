"""Replay 8+6 TPE study decisions using validation logs, without loading data."""
from argparse import ArgumentParser
from math import isfinite
from pathlib import Path
from statistics import mean

from audit_controlled import files
from audit_tuning import check, read
from tune import save
from tune12 import CASES, MODES, SEEDS, WARM, select


def replay_case(case, tests, trace):
    check(len(tests) == 2*len(SEEDS) and len(trace) == 14*len(tests), 'Incomplete study')
    fit, test = {'MTPL': (3040, 760), 'MMTPL': (2660, 380)}.get(case, (4111, 590))
    by_seed = {}
    for i, seed in enumerate(SEEDS):
        trials = trace[i*28:(i+1)*28]
        # Supply the logged RMSEs in evaluation order. Shared trials are not refit.
        values = iter(float(x['validation']) for x in trials[:14]+trials[14+WARM:])
        best, replay = select(case, seed, lambda p: (None, next(values)))
        check([{k: str(v) for k, v in r.items()} for r in replay] == trials,
              'TPE decisions, shared warm trials or validation fields differ')
        pair = tests[2*i:2*i+2]
        for r, mode in zip(pair, MODES, strict=True):
            winner = best[mode][0]
            check(all(str(v) == r[k] for k, v in winner.items()), 'Selection mismatch')
            check((int(r['n_fit']), int(r['n_test'])) == (fit, test), 'Wrong split')
            check(all(isfinite(float(r[k])) and float(r[k]) >= 0
                      for k in ('rmse', 'mae', 'nmse')) and
                  float(r['mae']) <= float(r['rmse'])+1e-12, 'Invalid test error')
        check(pair[0]['undefined'] == pair[1]['undefined'] and
              0 <= int(pair[0]['undefined']) < (190 if case in CASES[:2] else 42),
              'Task counts differ')
        if pair[0]['trial'] == pair[1]['trial'] and int(pair[0]['trial']) < WARM:
            check(all(pair[0][k] == pair[1][k] for k in ('rmse', 'mae', 'nmse')),
                  'Shared winners predicted differently')
        by_seed[seed] = pair

    for metric in ('validation', 'rmse', 'nmse', 'mae'):
        g, t = [[float(pair[j][metric]) for pair in by_seed.values()] for j in (0, 1)]
        deltas = [a-b for a, b in zip(t, g, strict=True)]
        yield dict(case=case, metric=metric, n=len(g), grid=mean(g), tpe=mean(t),
                   delta=mean(deltas), wins=sum(d < 0 for d in deltas),
                   ties=sum(d == 0 for d in deltas))


def audit(folder, *, variants=False, compact=False):
    check(not (variants and compact), 'Choose a single study')
    summary = []
    for case in (CASES[2:] if compact else CASES):
        suffix, variant = ('_two', 'two_folds') if case in CASES[:2] else ('_sparse', 'sparse')
        if compact:
            suffix, variant = '_compact', 'compact'
        tests, trials = files(folder, case + (suffix if variants or compact else ''))
        if compact:
            check(all(t.pop('accepted', None) in ('0', '1') for t in tests), 'Missing budget flag')
        if variants or compact:
            for r in tests+trials:
                check(r.pop('variant', None) == variant, 'Unexpected calibration or sparsity setting')
        for row in replay_case(case, tests, trials):
            summary.append(dict(row, variant=variant) if variants or compact else row)
    dest = folder/('compact.csv' if compact else 'variants.csv' if variants else 'summary.csv')
    if dest.exists():
        check(read(dest) == [{k: str(v) for k, v in r.items()} for r in summary],
              'Tuning summary mismatch')
    else:
        save(dest, summary)
    print('Replayed all validation-only TPE decisions, shared starts and selections.')


if __name__ == '__main__':
    ap = ArgumentParser(description=__doc__)
    ap.add_argument('folder', type=Path)
    study = ap.add_mutually_exclusive_group()
    study.add_argument('--compact', action='store_true', help='v14 compact Parkinsons')
    study.add_argument('--variants', action='store_true', help='Two-fold ratings and sparse voice')
    args = ap.parse_args()
    audit(args.folder, variants=args.variants, compact=args.compact)
