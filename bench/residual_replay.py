"""Hold the full model's selected index fixed and replay the corresponding controls."""
from argparse import ArgumentParser
from pathlib import Path

from audit_tuning import check, read
from controlled import NAMES, provider
from fast_models import queries
from repeated import load, partition
from residual_step import grid, train
from residual_study import BASES, RUNS
from tune import save

ARMS = ('full', 'proposal', 'global', 'local_shift', 'plain', 'uncentered', 'start')


def replay(data, name, mod, seed, history):
    # Input is the validation log only. The audit independently checks
    # its minimum against the complete original test log.
    rows = [r for r in history if int(r['seed']) == seed and r['label'] == 'full']
    check([int(r['trial']) for r in rows] == list(range(14)), 'Incomplete validation grid')
    winner = min(rows, key=lambda r: float(r['validation']))
    version, i = winner['version'], int(winner['trial'])
    x, y = partition(*data, name, 'MMTPL', seed)
    study, val = mod.prepare(x[0], y[0], x[1])
    p = list(grid(name))[i]
    cache = {}
    candidates = train(study, p, cache)
    models = {k: candidates[k][0] for k in ARMS}
    if name == 'Parkinsons':
        models['fixed_gain'] = train(study, p, cache, adaptive=False)['full'][0]
    q = queries(study.g, val)
    score = study.score(models['full'], q, y[1])['rmse']
    check(score == float(winner['validation']), 'Validation replay mismatch')
    test = x[2]
    if name == 'Parkinsons':
        extra = (y[0],) if version == 'metric' else ()
        test = mod.acoustic_coordinates(x[0], test, *extra)[1]
    query = queries(study.g, test)
    return [dict(dataset=name, version=version, seed=seed, trial=i, label=label,
                 validation=score, **study.score(theta, query, y[2]))
            for label, theta in models.items()]


def main():
    ap = ArgumentParser(description=__doc__)
    ap.add_argument('dataset', choices=NAMES)
    ap.add_argument('version', choices=('residual', 'metric'))
    ap.add_argument('--out', type=Path, default=Path('results/residual'))
    ap.add_argument('--cache', default='.cache')
    ap.add_argument('--seeds', nargs='+', type=int, default=BASES)
    ap.add_argument('--repeats', type=int, default=RUNS)
    args = ap.parse_args()
    mod = provider(args.dataset)
    if args.version == 'metric':
        if args.dataset != 'Parkinsons':
            ap.error('The acoustic metric requires Parkinsons')
        import voice9 as mod
    raw = load(args.dataset, args.cache)
    data = mod.transform(raw) if args.dataset == 'Parkinsons' else raw
    for base in args.seeds:
        stem = args.out/args.version/f'{args.dataset}_{base}'
        dest = stem.with_name(stem.name+'_paired.csv')
        if dest.exists() or args.repeats < 1:
            ap.error('Use a new replay destination and positive repeats')
        history = read(stem.with_name(stem.name+'_trials.csv'))
        check(all(r['dataset'] == args.dataset and r['version'] == args.version for r in history),
              'Wrong dataset or version')
        out = []
        for seed in range(base, base+args.repeats):
            out.extend(replay(data, args.dataset, mod, seed, history))
        save(dest, out)
        print(args.dataset, args.version, base, args.repeats, flush=True)


if __name__ == '__main__':
    main()
