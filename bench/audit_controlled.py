"""Check the matched 60-split study, then rebuild the paired tables offline."""
from argparse import ArgumentParser
from collections import defaultdict
from dataclasses import asdict
from math import isfinite
from pathlib import Path
from statistics import mean, stdev

from audit_levels import verify
from audit_tuning import check, read
from controlled import BATCHES, FIELDS, METHODS, NAMES, arms, candidates
from mt_compare import validate
from tune import save

COUNTS = {('MTPL', 'Computer'): (2280, 760, 3040, 760),
          ('MTPL', 'Parkinsons'): (3525, 1174, 4699, 1176),
          ('MMTPL', 'Computer'): (2660, 760, 2660, 380),
          ('MMTPL', 'Parkinsons'): (4111, 1174, 4111, 590)}
DIAGNOSTICS = {'start_at_full': ('start', 'full'), 'full_at_start': ('full', 'start')}
ERRORS = ('rmse', 'nmse', 'mae')


def seeds(bases):
    return [base+i for base in bases for i in range(10)]


def diagnostics(row, prefix):
    if row['part'] in ('start', 'linear'):
        check(all(row[prefix+k] == '' for k in FIELDS), 'Unexpected raw fit')
        return
    end, first = (float(row[prefix+k]) for k in ('final', 'initial'))
    check(0 <= end <= first and isfinite(first), 'Invalid objective')
    limit = 3 if row['method'] == 'MMTPL' else 2
    check(0 <= int(row[prefix+'target_steps']) <= limit, 'Invalid number of steps')
    for name in ('factor', 'local'):
        check(0 <= int(row[prefix+name+'_nnz']) <= int(row[prefix+name+'_size']),
              'Invalid sparsity counts')
    if row['part'] == 'global':
        check(int(row[prefix+'local_nnz']) == 0, 'Local terms in a global model')


def audit(rows, trace, method, dataset, expected, adaptive=False, mapped=False):
    """Verify the trial grid, first minima, borrowed indices and split sizes."""
    plans = candidates(dataset, method)
    grid = defaultdict(list)
    tested = {}
    parts = arms(method)
    counts = COUNTS[method, dataset]
    for row in trace + rows:
        check(row['method'] == method and row['dataset'] == dataset and
              int(row['adaptive']) == int(adaptive) and
              int(row.get('rating_map', 0)) == int(mapped), 'Wrong setting')
        check((int(row['n_train']), int(row['n_val'])) == counts[:2], 'Wrong split')
    for row in trace:
        i = int(row['trial'])
        check(0 <= i < len(plans), 'Invalid candidate')
        for k, v in asdict(plans[i]).items():
            movable = (adaptive and row['part'] not in ('start', 'linear') and
                       i >= 8 and k in ('factor', 'fusion', 'l1'))
            x = float(row[k])
            check(.25*v <= x <= 4*v if movable else x == v, 'Unexpected profile or penalty')
        check(0 <= float(row['validation']) < float('inf'), 'Invalid validation RMSE')
        diagnostics(row, '')
        grid[int(row['seed']), row['part']].append(row)
    check(set(grid) == {(s, a) for s in expected for a in parts}, 'Missing validation arm')
    winners = {}
    for key, group in grid.items():
        check([int(r['trial']) for r in group] == list(range(len(plans))), 'Wrong budget')
        winners[key] = min(group, key=lambda r: float(r['validation']))
    for row in rows:
        seed, label = int(row['seed']), row['label']
        part, source = DIAGNOSTICS.get(label, (label, label))
        check((seed, label) not in tested and part in parts and seed in expected,
              'Repeated or unexpected test row')
        trial = int(winners[seed, source]['trial'])
        check(all(row[k] == v for k, v in grid[seed, part][trial].items()), 'Wrong selection')
        check((int(row['n_fit']), int(row['n_test'])) == counts[2:], 'Wrong final sample size')
        check(all(0 <= float(row[k]) < float('inf') for k in ERRORS), 'Invalid error')
        check(0 <= int(row['undefined']) < (190 if dataset == 'Computer' else 42),
              'Invalid NMSE coverage')
        diagnostics(row, 'fit_')
        if method == 'MMTPL':
            check(all(row['fit_'+k] == row[k] for k in FIELDS), 'Changed MMTPL training fit')
        tested[seed, label] = row
    labels = (*parts, *DIAGNOSTICS)
    check(set(tested) == {(s, a) for s in expected for a in labels}, 'Missing test arm')
    for s in expected:
        check(len({tested[s, a]['undefined'] for a in labels}) == 1, 'Unequal NMSE coverage')
        for label, (part, _) in DIAGNOSTICS.items():
            a, b = tested[s, label], tested[s, part]
            if a['trial'] == b['trial']:
                check(all(a[k] == b[k] for k in b if k != 'label'), 'Inconsistent replay')
    return tested


def files(folder, stem):
    return [read(folder/(stem+suffix)) for suffix in ('.csv', '_trials.csv')]


def controls(root, method, name, ratios):
    if method == 'MTPL':
        out = {}
        for prefix, batches in [('', BATCHES[:3]), ('extra', BATCHES[3:])]:
            folder = root/'mt_baseline'/prefix/('ratios' if ratios else '')
            out.update(validate(folder/(name+'.csv'), seeds(batches), 14))
        for row in out.values():
            check(tuple(int(row[k]) for k in ('n_train', 'n_val', 'n_refit', 'n_test')) ==
                  COUNTS[method, name], 'MTPL baseline split mismatch')
        return out
    out = {}
    tag = 'Parkinsons_ratios' if ratios else ('Computer' if name == 'Computer' else 'log')
    for base in BATCHES:
        rows, trace = files(root/'baseline'/('ratios' if ratios else name), f'{tag}_{base}')
        check(all(r['dataset'] == name and int(r.get('ratios', 0)) == int(ratios)
                  for r in rows+trace), 'Wrong MMTPL baseline')
        batch = seeds([base])
        found = verify(rows, trace, batch, 14, False)
        out.update({s: found[s, 'full', '0'] for s in batch})
    return out


def summarize(method, name, arm, control, batch, indices, data):
    for metric in ERRORS:
        values = [float(data[s, arm][metric]) for s in indices]
        ref = [float(data[s, control][metric]) for s in indices]
        diff = [x-y for x, y in zip(values, ref, strict=True)]
        yield dict(method=method, dataset=name, batch=batch, n=len(values), arm=arm,
                   control=control, metric=metric, average=mean(values), sd=stdev(values),
                   reference=mean(ref), delta=mean(diff), sd_delta=stdev(diff),
                   wins=sum(d < 0 for d in diff), ties=diff.count(0.),
                   excluded=sum(int(data[s, arm]['undefined']) for s in indices)
                   if metric == 'nmse' else 0)


def compare(root, method, name, previous=True, adaptive=True):
    data = {}
    for base in BATCHES:
        stem = f'{method}_{name}_{base}'
        group = seeds([base])
        data.update(audit(*files(root/'matched', stem), method, name, group))
        if adaptive and base in BATCHES[-2:]:
            other = audit(*files(root/'adaptive', stem), method, name, group, True)
            for (s, a), row in other.items():
                if a in ('linear', 'start'):
                    check(all(row[k] == data[s, a][k] for k in row if k != 'adaptive'),
                          'Adaptive search changed the untrained control')
                check(row['undefined'] == data[s, a]['undefined'], 'Unequal coverage')
                data[s, 'adaptive_'+a] = row
    refs = [*arms(method)[1:], 'start_at_full']
    if previous:
        for label in (['previous', 'ratios'] if name == 'Parkinsons' else ['previous']):
            refs.append(label)
            for seed, row in controls(root, method, name, label == 'ratios').items():
                check(data[seed, 'full']['undefined'] == row['undefined'], 'Unequal coverage')
                data[seed, label] = row
    groups = [(str(b), [b]) for b in BATCHES]
    groups.extend([('reference', BATCHES[:4]), ('fresh', BATCHES[-2:]), ('all', BATCHES)])
    for batch, bases in groups:
        pairs = [('full', r) for r in refs] + [('full_at_start', 'start')]
        if adaptive and set(bases).issubset(BATCHES[-2:]):
            pairs += [('adaptive_full', 'full'), ('adaptive_full', 'start')]
            if method == 'MMTPL':
                pairs += [('adaptive_full', 'adaptive_local'), ('adaptive_full', 'adaptive_global')]
        for arm, ref in pairs:
            yield from summarize(method, name, arm, ref, batch, seeds(bases), data)


def compare_map(root, method):
    """Supplementary supervised preprocessing on the same and two new batches."""
    new = (320270, 330270)
    data = {}
    for base in BATCHES+new:
        stem = f'{method}_Computer_{base}'
        batch = seeds([base])
        plain = audit(*files(root/'matched', stem), method, 'Computer', batch)
        mapped = audit(*files(root/'mapped', stem), method, 'Computer', batch, mapped=True)
        for s in batch:
            data[s, 'plain'] = plain[s, 'full']
            check(plain[s, 'full']['undefined'] == mapped[s, 'full']['undefined'],
                  'Unequal coverage')
        data.update(mapped)
    refs = ['plain', *arms(method)[1:], 'start_at_full']
    groups = [(str(b), [b]) for b in BATCHES+new]
    for label, batches in groups+[('reference', BATCHES), ('fresh', new), ('all', BATCHES+new)]:
        for ref in refs:
            yield from summarize(method, 'Computer', 'full', ref, label, seeds(batches), data)


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('--matched-only', action='store_true',
                   help='Check just the four fixed searches and their internal controls')
    p.add_argument('--rating-map', action='store_true',
                   help='Audit the optional Computer design map only')
    args = p.parse_args()
    if args.rating_map:
        if args.matched_only:
            p.error('Choose one audit at a time')
        rows = [r for m in METHODS for r in compare_map(args.root, m)]
        path = args.root/'design.csv'
        save(path, rows)
        print(f'Checked 160 design pairs, wrote {len(rows)} comparisons to {path}')
        return
    extra = not args.matched_only
    rows = [r for m in METHODS for d in NAMES for r in compare(args.root, m, d, extra, extra)]
    path = args.root/('comparison.csv' if extra else 'matched_only.csv')
    save(path, rows)
    print(f'Checked 240 split and method combinations, wrote {len(rows)} comparisons to {path}')


if __name__ == '__main__':
    main()
