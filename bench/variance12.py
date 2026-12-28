"""Count small Parkinsons test denominators under random row holdouts.

This is a post-evaluation diagnostic. It reads responses across all folds
and must never be used to fit, select or filter a model or a split.
"""
import argparse
from collections import Counter
from fractions import Fraction
from itertools import combinations
from math import comb, isclose, prod
from pathlib import Path

import numpy as np

from audit_tuning import check, read
from tune import save

METHODS = {'MMTPL': .7, 'MTPL': .6}
TEST_ROWS = {'MMTPL': 590, 'MTPL': 1176}
DIVISORS = (1000, 10000, 100000)
EVENTS = ('zero',) + tuple(f'positive_{d}' for d in DIVISORS)
SEEDS = tuple(b+i for b in (1180270, 1190270, 1200270) for i in range(20))
SCALE = 10000


def pair_sum(z):
    """Sum of all unordered squared pair differences, in integer units."""
    return len(z)*sum(a*a for a in z)-sum(z)**2


def sample_size(n, method):
    # Keep the exact order of floating-point operations in repeated.partition.
    return n-round((METHODS[method]+.2)*n)


def integers(y):
    y = np.asarray(y)*SCALE
    check(np.isfinite(y).all() and np.max(np.abs(y-y.round())) < 1e-7,
          'Expected at most four decimal places')
    return [int(v) for v in y.round()]


def tail_counts(z, k, divisors=DIVISORS):
    """Exact counts for zero and small positive sample variances.

    Each original row is distinguishable. Enumerate grouped multiplicities
    with a lower bound on the sum of squared pair differences. All decisions
    and all counts use Python integers.
    """
    z = sorted(z)
    n = len(z)
    check(2 <= k <= n and divisors and min(divisors) > 0, 'Invalid tail query')
    full = pair_sum(z)
    limits = [full*k*(k-1)//(d*n*(n-1)) for d in divisors]
    maximum = max(limits)
    result = [0]*(1+len(divisors))
    groups = []
    offset = 0
    for value, count in Counter(z).items():
        choices = [(j, comb(count, j)) for j in range(1, min(count, k)+1)]
        # Cheapest possible cross terms to a fixed prefix of smaller values.
        prefix = [(0, 0)]
        for v in z[offset:offset+k]:
            a, b = prefix[-1]
            prefix.append((a+v, b+v*v))
        groups.append((value, choices, prefix))
        offset += count

    def visit(start, r, s, q, weight):
        # k-r rows already chosen, with sum s and sum of squares q.
        for i in range(start, len(groups)):
            value, choices, prefix = groups[i]
            if len(prefix) <= r:
                break
            a, b = prefix[r]
            # Prefix pairs + minimum cross cost. Future pair costs are
            # nonnegative and the cross bound cannot decrease as i grows.
            if k*q-s*s+(k-r)*b-2*s*a > maximum:
                break
            for j, multiplicity in choices:
                sj = s+j*value
                qj = q+j*value*value
                w = weight*multiplicity
                if j < r:
                    visit(i+1, r-j, sj, qj, w)
                    continue
                score = k*qj-sj*sj
                if score == 0:
                    result[0] += w
                else:
                    for column, limit in enumerate(limits, 1):
                        if score <= limit:
                            result[column] += w
                break

    visit(0, k, 0, 0, 1)
    check(result[0] == sum(comb(c, k) for c in Counter(z).values()), 'Zero count mismatch')
    return result


def calculate(cache):
    from repeated import load
    _, responses = load('Parkinsons', cache)
    rows, reference = [], []
    samples = [integers(y) for y in responses]
    for method in METHODS:
        for i, z in enumerate(samples):
            n = len(z)
            k = sample_size(n, method)
            counts = tail_counts(z, k)
            rows.append(dict(method=method, task=i, n=n, k=k,
                             full_pairs=pair_sum(z), subsets=comb(n, k),
                             **dict(zip(EVENTS, counts, strict=True))))
    # Replay denominator-only coverage of the published v11 seeds. Draw each
    # task permutation in sequence, exactly as in repeated.partition.
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        for i, z in enumerate(samples):
            k = sample_size(len(z), 'MMTPL')
            test = [z[j] for j in rng.permutation(len(z))[-k:]]
            reference.append(dict(seed=seed, task=i, k=k, test_pairs=pair_sum(test)))
    return rows, reference


def summarize(rows, reference):
    """Audit the records and recompute probabilities from exact counts."""
    check(len(rows) == 84 and len(reference) == 42*len(SEEDS), 'Incomplete tables')
    by_method = {method: {} for method in METHODS}
    for row in rows:
        method = row['method']
        t, n, k, full, subsets = (int(row[key]) for key in
                                  ('task', 'n', 'k', 'full_pairs', 'subsets'))
        check(method in METHODS and 0 <= t < 42 and t not in by_method[method],
              'Unknown or repeated task')
        check(2 <= k <= n <= 5875 and k == sample_size(n, method) and
              subsets == comb(n, k) and 0 < full, 'Invalid subset design')
        counts = [int(row[key]) for key in EVENTS]
        check(min(counts) >= 0 and counts[1:] == sorted(counts[1:], reverse=True)
              and sum(counts[:2]) <= subsets, 'Impossible tail counts')
        by_method[method][t] = (n, k, full, [Fraction(c, subsets) for c in counts])
    for method, group in by_method.items():
        check(len(group) == 42 and sum(x[0] for x in group.values()) == 5875 and
              sum(x[1] for x in group.values()) == TEST_ROWS[method], 'Wrong fold sizes')
        for t, (n, _, full, _) in group.items():
            a, _, b, _ = by_method['MMTPL'][t]
            check((n, full) == (a, b), 'Inconsistent population')
    found = {event: set() for event in EVENTS}
    seen = set()
    for row in reference:
        seed, i, k, test = (int(row[key]) for key in ('seed', 'task', 'k', 'test_pairs'))
        check(seed in SEEDS and 0 <= i < 42 and (seed, i) not in seen, 'Invalid holdout')
        seen.add((seed, i))
        n, actual, full, risk = by_method['MMTPL'][i]
        check(actual == k and 0 <= test <= full, 'Invalid test pair sum')
        flags = [test == 0]+[0 < test*d*n*(n-1) <= full*k*(k-1) for d in DIVISORS]
        for event, hit, probability in zip(EVENTS, flags, risk, strict=True):
            if hit:
                check(probability > 0, 'Observed impossible event')
                found[event].add(seed)
    out = []
    for method, group in by_method.items():
        for j, event in enumerate(EVENTS):
            risks = [x[3][j] for x in group.values()]
            no_event = prod(1-p for p in risks)
            out.append(dict(method=method, event=event,
                            tasks_with_risk=sum(p > 0 for p in risks),
                            per_split=float(1-no_event), any_10=float(1-no_event**10),
                            any_60=float(1-no_event**60),
                            v11_splits_60=len(found[event]) if method == 'MMTPL' else ''))
    return out


def match_v11(reference, path):
    """Cross-check both feature routes without reading any error column."""
    source = {(int(r['seed']), int(r['task'])): r for r in reference}
    expected = {(v, s, i) for v in ('residual', 'metric') for s, i in source}
    for r in read(path):
        seed, i = int(r['seed']), int(r['task'])
        key = r['version'], seed, i
        check(key in expected, 'Unexpected or repeated v11 row')
        expected.remove(key)
        k = int(source[seed, i]['k'])
        variance = int(source[seed, i]['test_pairs'])/(SCALE**2*k*(k-1))
        check(k == int(r['n']) and isclose(variance, float(r['variance']),
              rel_tol=1e-10, abs_tol=1e-14), 'Historical denominator mismatch')
    check(not expected, 'Missing v11 task')
    print('All 5,040 v11 denominators agree with their original test draws.')


def verify(path, rows):
    expected = [{k: str(v) for k, v in row.items()} for row in rows]
    check(read(path) == expected, f'Mismatch in {path.name}')


def test():
    divisors = (1, 2, 10, *DIVISORS)
    examples = [[2]*6, [0, 0, 0, 1, 2, 500, 500], [1, 4, 4, 1, 1, 4, 4, 7, 12]]
    rng = np.random.default_rng(1337)
    examples += [rng.integers(-4, 5, 9).tolist() for _ in range(20)]
    for z in examples:
        for k in range(2, len(z)+1):
            n = len(z)
            values = [pair_sum(t) for t in combinations(z, k)]
            truth = [values.count(0)]
            for d in divisors:
                truth.append(sum(0 < v*d*n*(n-1) <= pair_sum(z)*k*(k-1) for v in values))
            check(tail_counts(z, k, divisors) == truth, 'Failed exhaustive example')
    print('Exact counts match all toy subsets, including ties and zero variance.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--out', type=Path)
    action.add_argument('--audit', type=Path)
    action.add_argument('--replay', type=Path)
    action.add_argument('--check', action='store_true')
    parser.add_argument('--cache', default='.cache')
    parser.add_argument('--v11-tasks', type=Path)
    a = parser.parse_args()
    if a.check:
        return test()
    folder = a.out or a.audit or a.replay
    counts, history, summary = [folder/(s+'.csv') for s in ('counts', 'reference', 'summary')]
    if a.audit:
        rows, reference = read(counts), read(history)
    else:
        rows, reference = calculate(a.cache)
    if a.v11_tasks:
        match_v11(reference, a.v11_tasks)
    results = summarize(rows, reference)
    if a.out:
        folder.mkdir(parents=True, exist_ok=True)
        check(not any(p.exists() for p in (counts, history, summary)), 'Choose fresh paths')
        for path, records in ((counts, rows), (history, reference), (summary, results)):
            save(path, records)
    else:
        verify(summary, results)
        if a.replay:
            verify(counts, rows)
            verify(history, reference)
    print('Checked 84 denominator counts and 2,520 historical task splits.')


if __name__ == '__main__':
    main()
