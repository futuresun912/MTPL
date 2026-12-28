"""Time matched Computer calibrations and complete workflows. See ratings13.md."""
from argparse import ArgumentParser
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from statistics import median
from time import process_time_ns
from unittest.mock import patch

import numpy as np

import ratings12 as current
from audit_tuning import check, read
from repeated import load
from tune import save

REFERENCE = 'cd28c7769b23a07fad8b9329086c338b47075a4b4d89da2f15cc7d8454623017'
SEEDS = range(1390270, 1390276)
VERSIONS = ('v12', 'v13')


def reference(folder):
    """Only ratings12.py changed in this path. Both use the same dependencies."""
    path = folder/'ratings12.py'
    check(sha256(path.read_bytes().replace(b'\r\n', b'\n')).hexdigest() == REFERENCE,
          'Expected the v12 ratings12.py reference')
    spec = spec_from_file_location('ratings12_reference', path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def check_masks(data):
    """Compare shared geometry with rebuilding and perturb the withheld responses."""
    for method in current.METHODS:
        xs, ys = current.partition(*data, 'Computer', method, current.BASE)
        f = current.prepare(method, xs[0], ys[0], xs[1])
        x, y = np.stack(xs[0]), np.stack(ys[0])
        catalogue = f.fields['designs']
        for folds in (4, 2):
            held = np.array_split(np.arange(x.shape[1]), folds)[0]
            expected = current.inner(x, y, method, held)
            actual = current.inner(x, y, method, held, catalogue=catalogue)
            for a, b in zip(expected, actual, strict=True):
                np.testing.assert_array_equal(a, b)
            altered = y.copy()
            altered[:, held] += 100.
            terms, residual = current.inner(x, altered, method, held, catalogue=catalogue)
            np.testing.assert_array_equal(terms, actual[0])
            np.testing.assert_allclose(residual-actual[1], 100., rtol=0, atol=1e-12)
        for bad in (1, 3, 4.5):
            try:
                current.learn(f, folds=bad)
            except ValueError:
                continue
            raise AssertionError('Invalid calibration budget accepted')
        print(method, 'cache parity and mask isolation passed for four and two folds.')


def timed(module, data, method, seed):
    calibration, times, predictions = [], [], {}
    learn = module.learn

    def record(fold):
        start = process_time_ns()
        beta = learn(fold)
        times.append(process_time_ns()-start)
        calibration.append(beta)
        return beta

    with patch.object(module, 'learn', record):
        start = process_time_ns()
        rows, trials = module.run(data, method, seed, predictions=predictions)
        elapsed = process_time_ns()-start
    check(len(calibration) == (2 if method == 'MTPL' else 1), 'Wrong refit count')
    check(len(trials) == 42 and len(rows) == 3 and tuple(predictions) == current.ARMS,
          'Incomplete workflow')
    return elapsed, sum(times), rows, trials, np.stack(calibration), np.stack(list(predictions.values()))


def pair(old, data, method, seed, reverse):
    modules = {'v12': old, 'v13': current}
    order = VERSIONS[::-1] if reverse else VERSIONS
    results = {k: timed(modules[k], data, method, seed) for k in order}
    a, b = (results[k] for k in VERSIONS)
    check(a[2:4] == b[2:4], 'Changed selected results or trial records')
    for x, y in zip(a[4:], b[4:], strict=True):
        check(np.isfinite(x).all() and x.shape == y.shape and x.dtype == y.dtype
              and x.tobytes() == y.tobytes(), 'Changed coefficients or predictions')
    return dict(method=method, seed=seed, first=order[0], v12_ns=a[0], v13_ns=b[0],
                v12_learn_ns=a[1], v13_learn_ns=b[1], equal=1,
                selected=a[2][-1]['trial'], calibrations=len(a[4]), predictions=a[5].size)


def summarize(records):
    check(len(records) == len(SEEDS)*len(current.METHODS), 'Unexpected timing rows')
    summary = []
    for method in current.METHODS:
        part = [r for r in records if r['method'] == method]
        mt = method == 'MTPL'
        for i, (r, seed) in enumerate(zip(part, SEEDS, strict=True)):
            check(int(r['seed']) == seed and r['first'] == VERSIONS[i % 2] and
                  int(r['equal']) == 1 and 0 <= int(r['selected']) < 14 and
                  int(r['calibrations']) == (2 if mt else 1) and
                  int(r['predictions']) == 3*(760 if mt else 380) and
                  all(int(r[v+'_ns']) > int(r[v+'_learn_ns']) > 0 for v in VERSIONS),
                  'Invalid timing pair')
        for label, suffix in [('learn', '_learn_ns'), ('workflow', '_ns')]:
            a, b = [[int(r[v+suffix]) for r in part] for v in VERSIONS]
            summary.append(dict(method=method, scope=label, pairs=len(part),
                                v12_s=median(a)/1e9, v13_s=median(b)/1e9,
                                speedup=median(a)/median(b),
                                wins=sum(y < x for x, y in zip(a, b, strict=True))))
    return summary


def main(args):
    pairs, summary = args.out/'speed_pairs.csv', args.out/'speed_summary.csv'
    if args.check:
        check_masks(load('Computer', args.cache))
        return
    if args.audit:
        rows = summarize(read(pairs))
        check(read(summary) == [{k: str(v) for k, v in r.items()} for r in rows],
              'Timing summary mismatch')
        print('Verified Computer timing summaries and coverage.')
        return
    args.out.mkdir(parents=True, exist_ok=True)
    check(not pairs.exists() and not summary.exists(), 'Choose a fresh output path')
    old, data = reference(args.reference), load('Computer', args.cache)
    records = []
    for method in current.METHODS:
        pair(old, data, method, SEEDS.start-1, False)
        for i, seed in enumerate(SEEDS):
            row = pair(old, data, method, seed, i % 2)
            records.append(row)
            print(row, flush=True)
            save(pairs, records)
    save(summary, summarize(records))


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--cache', default='.cache')
    parser.add_argument('--out', type=Path, default=Path('results/ratings13'))
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--reference', type=Path)
    action.add_argument('--check', action='store_true')
    action.add_argument('--audit', action='store_true')
    main(parser.parse_args())
