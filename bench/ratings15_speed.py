"""Time v14 and v15 Computer workflows and verify identical scores. See ratings15.md."""
from argparse import ArgumentParser
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
from itertools import permutations
from pathlib import Path
from statistics import median
import sys
from time import process_time_ns
from unittest.mock import patch

import numpy as np

from ratings13_speed import check, current, load, read, save

BASE = 1540270
VERSIONS = ('v14', 'v15', 'full_only')
ORDERS = list(permutations(VERSIONS))
FILES = {
    'rating_prior': 'a300f457a1ad5d8aeb7245d3e629d635cea7da9abb4b4c333168005c05503f65',
    'ratings11': 'd8ff126b02e942388dccb0e7d4f3bde0d1470c65aeb833116cf58aeb6a6b8a9a',
    'ratings12': 'd89aaa1183e4d9d465151e5579db485c34053ef55e60a385247cf553e1638a4f',
}


def reference(folder):
    """Use the v14 versions of all three changed modules, with shared dependencies."""
    with patch.dict(sys.modules):
        for name, digest in FILES.items():
            path = folder/(name+'.py')
            check(sha256(path.read_bytes().replace(b'\r\n', b'\n')).hexdigest() == digest,
                  'Expected v14 '+name)
            spec = spec_from_file_location(name, path)
            module = module_from_spec(spec)
            sys.modules[name] = module
            spec.loader.exec_module(module)
        return sys.modules['ratings12']


def timed(module, data, method, seed, solo):
    beta, predictions = [], {}
    learn = module.learn

    def record(fold):
        beta.append(learn(fold))
        return beta[-1]

    args = {'full_only': True} if solo else {}
    with patch.object(module, 'learn', record):
        start = process_time_ns()
        tests, trials = module.run(data, method, seed, predictions=predictions, **args)
        elapsed = process_time_ns()-start
    arms = ('full',) if solo else current.ARMS
    check(len(beta) == (2 if method == 'MTPL' else 1) and tuple(predictions) == arms
          and tuple(r['arm'] for r in tests) == arms and len(trials) == 14*len(arms),
          'Incomplete fit')
    return elapsed, tests, trials, np.stack(beta), predictions


def compare(old, data, method, seed, order):
    records = {k: timed(old if k == 'v14' else current, data, method, seed, k == 'full_only')
               for k in order}
    _, tests, trials, beta, pred = records['v14']
    for key in VERSIONS[1:]:
        _, actual, trace, coef, out = records[key]
        check(actual == [r for r in tests if r['arm'] in out] and
              trace == [r for r in trials if r['arm'] in out], 'Changed trial or score')
        for a, b in [(beta, coef), *((pred[k], out[k]) for k in out)]:
            check(a.shape == b.shape and a.dtype == b.dtype and np.isfinite(a).all()
                  and a.tobytes() == b.tobytes(), 'Changed calibration or predictions')
    return dict(method=method, seed=seed, order='/'.join(order), exact=1,
                calibrations=len(beta), predictions=sum(a.size for a in pred.values()),
                selected=tests[-1]['trial'], rmse=tests[-1]['rmse'],
                **{k+'_ns': records[k][0] for k in VERSIONS})


def summarize(rows):
    result = []
    check(len(rows) == len(current.METHODS)*len(ORDERS), 'Incomplete timing table')
    for method in current.METHODS:
        part = [r for r in rows if r['method'] == method]
        mt = method == 'MTPL'
        for i, (r, order) in enumerate(zip(part, ORDERS, strict=True)):
            check(int(r['seed']) == BASE+i and r['order'] == '/'.join(order)
                  and int(r['exact']) == 1 and 0 <= int(r['selected']) < 14
                  and 0 <= float(r['rmse']) < np.inf
                  and int(r['calibrations']) == (2 if mt else 1)
                  and int(r['predictions']) == (2280 if mt else 1140)
                  and all(int(r[k+'_ns']) > 0 for k in order), 'Invalid timing row')
        a = [int(r['v14_ns']) for r in part]
        for key in VERSIONS[1:]:
            b = [int(r[key+'_ns']) for r in part]
            result.append(dict(method=method, variant=key, n=len(part), v14_s=median(a)/1e9,
                               current_s=median(b)/1e9, speedup=median(a)/median(b),
                               wins=sum(y < x for x, y in zip(a, b, strict=True))))
    return result


def check_full_only():
    """An offline catalogue: test labels cannot influence the full-only fit."""
    rng = np.random.default_rng(BASE-2)
    x = [rng.normal(size=(20, 13))]*32
    y = rng.normal(size=(len(x), 20))
    for method in current.METHODS:
        seed = BASE-2
        _, ids = current.partition(x, [np.arange(20)]*len(x), 'Computer', method, seed)
        altered = y.copy()
        altered[np.arange(len(x))[:, None], np.stack(ids[2])] += 100.
        _, rows, trace, coef, pred = timed(current, (x, y), method, seed, False)
        _, other, log, fit, out = timed(current, (x, altered), method, seed, True)
        check(log == [r for r in trace if r['arm'] == 'full']
              and other[0]['trial'] == rows[-1]['trial']
              and other[0]['rmse'] > rows[-1]['rmse']+80, 'Test isolation failed')
        np.testing.assert_array_equal(coef, fit)
        np.testing.assert_array_equal(pred['full'], out['full'])
        print(method, 'full-only selection, calibration and prediction isolation passed.')


def main(args):
    if args.check:
        check_full_only()
        return
    log, summary = args.out/'times.csv', args.out/'summary.csv'
    if args.audit:
        rows = summarize(read(log))
        check(read(summary) == [{k: str(v) for k, v in row.items()} for row in rows],
              'Summary mismatch')
        print('Verified Computer v15 timing and parity logs.')
        return
    check(not log.exists() and not summary.exists(), 'Choose fresh output paths')
    args.out.mkdir(parents=True, exist_ok=True)
    old, data = reference(args.reference), load('Computer', args.cache)
    rows = []
    for method in current.METHODS:
        compare(old, data, method, BASE-1, ORDERS[0])
        for i, order in enumerate(ORDERS):
            row = compare(old, data, method, BASE+i, order)
            print(row, flush=True)
            rows.append(row)
            save(log, rows)
    save(summary, summarize(rows))


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--cache', default='.cache')
    parser.add_argument('--out', type=Path, default=Path('results/ratings15'))
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--reference', type=Path)
    action.add_argument('--audit', action='store_true')
    action.add_argument('--check', action='store_true')
    main(parser.parse_args())
