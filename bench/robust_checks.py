"""Rebuild paired WQ and voice comparisons, optionally refit validation winners."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
from audit_levels import verify
from audit_tuning import check, read
from computer5_audit import summarize
from fast_models import parameters, queries
from paired_levels import Plan
from repeated import load, partition
from tune import save
from voice import Voice, whiten
from water import Water, indicators, PROFILES

LEVELS = ('full', 'global', 'local')
BATCHES = [60270, 70270, 100270, 150270]
STEM = {'WQ': 'sqrt', 'Parkinsons': 'log'}


def selection(trials, name, seeds, budget):
    groups = {(s, part): [] for s in seeds for part in LEVELS}
    for r in trials:
        key = int(r['seed']), r['part']
        check(key in groups and not {'rmse', 'mae', 'nmse', 'pre_rmse'}.intersection(r),
              'Expected validation rows for the requested seeds only')
        check(0 <= float(r['validation']) < np.inf, 'Invalid score')
        if name == 'WQ':
            val = float(r['val_rmse']) + .7*float(r['val_mae'])
            val += .25*float(r['train_scale'])*float(r['val_nmse'])
            check(int(r['sqrt_input']) == 1 and abs(float(r['validation'])-val)<1e-12,
                  'Incorrect transformation or validation score')
            profile = tuple(float(r[k]) for k in ('ridge','blend','clip'))
            check(0 <= int(r['profile']) < len(PROFILES) and
                  profile == PROFILES[int(r['profile'])], 'Unexpected WQ start')
        else:
            check(r['dataset']=='Parkinsons' and 0 < float(r['scale']) < np.inf,
                  'Unexpected log voice start')
        groups[key].append(r)
    for group in groups.values():
        check([int(r['trial']) for r in group] == list(range(budget)), 'Incomplete search')
    return {key: min(group, key=lambda r: float(r['validation'])) for key, group in groups.items()}


def config(name, r):
    keys = ('ridge','blend','clip') if name == 'WQ' else ('strength','noise','residual')
    return Plan(*(float(r[k]) for k in keys+('factor','fusion','l1','rate','smooth')))


def combined_fit(raw, name, seed, selected):
    """Use train+validation for a separate sensitivity analysis after selection."""
    data = indicators(raw) if name == 'WQ' else ([np.log(v) for v in raw[0]], raw[1])
    x, y = partition(*data, name, 'MMTPL', seed)
    train = [np.vstack(v) for v in zip(*x[:2], strict=True)]
    target = [np.concatenate(v) for v in zip(*y[:2], strict=True)]
    if name == 'WQ':
        z = train[0][:, :-1]
        mu, scale = z.mean(0), z.std(0)
        scale[scale < 1e-10] = 1.

        def transform(a):
            return [np.column_stack(((a[:, :-1]-mu)/scale, np.ones(len(a))))]*len(train)
        study, test = Water(transform(train[0]), target), transform(x[2][0])
    else:
        a, _, test = whiten(train, x[1], x[2])
        study = Voice(a, target)
    models = []
    for part in LEVELS:
        row = selected[seed, part]
        plan = config(name, row)
        theta, info = study.model(plan, part)
        a, b = study.initialize(plan)
        if part == 'global':
            b[study.g.T:] = 0.
        models.append((dict(seed=seed, part=part, trial=row['trial'], validation=row['validation'],
                            n_train=study.g.n, **vars(plan), **info), theta, parameters(study.g, a, b)))
    q = queries(study.g, test)
    out = []
    for row, theta, start in models:
        before = study.score(start, q, y[2])
        out.append(dict(**row, pre_rmse=before['rmse'], pre_mae=before['mae'],
                        pre_nmse=before['nmse'], **study.score(theta, q, y[2])))
    return out


def batch(root, name, base, repeats, budget, mode, raw):
    seeds = range(base, base+repeats)
    stem = f'{STEM[name]}_{base}'
    trials = read(root/(stem+'_trials.csv'))
    chosen = selection(trials, name, seeds, budget)
    path = root/'refit'/(stem+'.csv')
    if mode == 'refit':
        check(not path.exists(), 'Use an empty refit folder')
        path.parent.mkdir(parents=True, exist_ok=True)
        save(path, [r for s in seeds for r in combined_fit(raw, name, s, chosen)])
        return
    old, history = [read(root/'v4'/f'{name}_{base}{suffix}.csv') for suffix in ('','_trials')]
    check(all(r['dataset']==name and int(r['ratios'])==0 for r in old+history), 'Wrong reference')
    groups = {'v4': verify(old, history, seeds, budget, False),
              'v5': verify(read(root/(stem+'.csv')), trials, seeds, budget, False)}
    if mode == 'audit-refit':
        refitted = {}
        for r in read(path):
            s, part = int(r['seed']), r['part']
            key = s, part, '0'
            check(key in groups['v5'] and key not in refitted, 'Unexpected refit')
            winner = chosen[s, part]
            check(all(float(r[k])==v for k,v in vars(config(name, winner)).items()) and
                  all(r[k]==winner[k] for k in ('trial','validation')), 'Refit mismatch')
            check(int(r['n_train'])=={'WQ': 15264, 'Parkinsons': 5285}[name] and
                  0 <= float(r['final']) <= float(r['initial']) < np.inf and
                  (part != 'global' or int(r['local_nnz'])==0), 'Invalid refit')
            refitted[key] = r
        check(refitted.keys()==groups['v5'].keys(), 'Missing refit')
        groups['refit'] = refitted
    for ver, values in groups.items():
        for r in values.values():
            check(int(r['undefined'])==0 and all(0 <= float(r[k]) < np.inf
                  for k in ('rmse','mae','nmse','pre_rmse') +
                  (() if ver=='v4' else ('pre_mae','pre_nmse'))), 'Invalid coverage')
    return {s: {f'{v}_{p}': g[s,p,'0'] for v,g in groups.items() for p in LEVELS} for s in seeds}


def main():
    ap = ArgumentParser(description=__doc__)
    ap.add_argument('name', choices=STEM)
    ap.add_argument('root', type=Path)
    ap.add_argument('--mode', choices=['audit','refit','audit-refit'], default='audit')
    ap.add_argument('--cache', default='.cache')
    ap.add_argument('--seeds', type=int, nargs='+', default=BATCHES)
    ap.add_argument('--repeats', type=int, default=10)
    ap.add_argument('--extra', type=int, default=6)
    a = ap.parse_args()
    ids = [s+i for s in a.seeds for i in range(a.repeats)]
    if not ids or a.extra<0 or len(ids)!=len(set(ids)) or min(ids)<0 or max(ids)>=2**32:
        ap.error('Invalid seed range or budget')
    raw = load(a.name, a.cache) if a.mode == 'refit' else None
    pooled, rows = {}, []
    for base in a.seeds:
        data = batch(a.root, a.name, base, a.repeats, 8+a.extra, a.mode, raw)
        if data:
            rows.extend(summarize(data, base))
            pooled.update(data)
    if pooled:
        if a.seeds == BATCHES and a.repeats == 10:
            rows.extend(summarize({k: v for k,v in pooled.items() if k<150270}, 'reference'))
        rows.extend(summarize(pooled, 'all'))
        save(a.root/('comparison.csv' if a.mode=='audit' else 'refit_comparison.csv'), rows)
    print(a.mode, a.name, len(ids), 'splits')


if __name__ == '__main__':
    main()
