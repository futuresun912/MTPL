"""Match v13 against the default and optional v14 paths. See ratings14.md."""
from argparse import ArgumentParser
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
from itertools import permutations
import os
from pathlib import Path
from statistics import median

import numpy as np

from ratings13_speed import check, current, load, read, save, timed

REFERENCE = '2d2f33c010e9e9a870331ab1495488b6afaaf1168d095433c8684ba8af267dd8'
COV = 'MTPL_RATING_COV_LIB'
ORDERS = list(permutations(('v13', 'default', 'ldl')))
BASE = 1450270


def reference(folder):
    path = folder/'ratings12.py'
    check(sha256(path.read_bytes().replace(b'\r\n', b'\n')).hexdigest() == REFERENCE,
          'Expected v13 ratings12.py')
    spec = spec_from_file_location('v13_rating', path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def compare(old, data, method, seed, order, lib):
    times, logs = {}, {}
    for key in order:
        if key == 'ldl':
            os.environ[COV] = str(lib.resolve())
        try:
            result = timed(old if key == 'v13' else current, data, method, seed)
        finally:
            os.environ.pop(COV, None)
        times[key+'_ns'] = result[0]
        logs[key] = result[2:]
    a, b, c = (logs[k] for k in ORDERS[0])
    check(a[:2] == b[:2] and all(u.tobytes() == v.tobytes()
          for u, v in zip(a[2:], b[2:], strict=True)), 'Default path changed')
    for original, fast in zip(a[:2], c[:2], strict=True):
        for r, q in zip(original, fast, strict=True):
            check(r.keys() == q.keys(), 'Record columns changed')
            for k, val in r.items():
                if isinstance(val, str) or k in ('trial', 'fraction', 'fit_fraction'):
                    check(val == q[k], 'Changed choice')
                else:
                    check(abs(val-q[k]) <= 1e-10*(1+abs(val)), 'Changed score')
    errors = [float(np.max(np.abs(x-y))) for x, y in zip(a[2:], c[2:], strict=True)]
    check(max(errors) <= 1e-10 and np.isfinite(errors).all(), 'LDL tolerance exceeded')
    return dict(method=method, seed=seed, order='/'.join(order), **times, exact=1,
                selected=a[0][-1]['trial'], predictions=a[3].size,
                max_beta_error=errors[0], max_prediction_error=errors[1])


def summarize(rows):
    result = []
    check(len(rows) == 2*len(ORDERS), 'Incomplete experiment')
    for method in current.METHODS:
        group = [r for r in rows if r['method'] == method]
        for i, (r, order) in enumerate(zip(group, ORDERS, strict=True)):
            check(int(r['seed']) == BASE+i and r['order'] == '/'.join(order)
                  and int(r['exact']) == 1 and 0 <= int(r['selected']) < 14
                  and int(r['predictions']) == (2280 if method == 'MTPL' else 1140)
                  and all(0 <= float(r[k]) <= 1e-10 for k in ('max_beta_error', 'max_prediction_error'))
                  and all(int(r[k+'_ns']) > 0 for k in order), 'Invalid timing or parity log')
        def times(k):
            return [int(r[k+'_ns']) for r in group]
        a = times('v13')
        for k in ('default', 'ldl'):
            b = times(k)
            result.append(dict(method=method, variant=k, n=len(group), v13_s=median(a)/1e9,
                               v14_s=median(b)/1e9, speedup=median(a)/median(b),
                               wins=sum(v < u for u, v in zip(a, b, strict=True))))
    return result


def check_kernel(lib):
    inverse = current._posterior(str(lib.resolve()))
    rng = np.random.default_rng(1450269)
    for n in (1, 7, 8, 9, 190):
        a = rng.normal(size=(n, 14, 14))
        m = a @ a.swapaxes(1, 2)+np.eye(14)
        np.testing.assert_allclose(inverse(m[::-1]), np.linalg.inv(m[::-1]), atol=1e-12, rtol=0)
        m[0, 0, 1] += 1.  # asymmetric, must fall back
        np.testing.assert_array_equal(inverse(m), np.linalg.inv(m))
        m[0, 0, 0] = -1.  # nonpositive pivot
        np.testing.assert_array_equal(inverse(m), np.linalg.inv(m))
    print('Covariance checks passed.')


def main(args):
    pairs, summary = args.out/'triples.csv', args.out/'summary.csv'
    if args.audit:
        rows = summarize(read(pairs))
        check(read(summary) == [{k: str(v) for k, v in r.items()} for r in rows], 'Summary mismatch')
        print('Verified Computer v14 timing and parity logs.')
        return
    check(args.lib and not os.getenv(COV), 'Specify --lib and unset '+COV)
    check_kernel(args.lib)
    check(not pairs.exists() and not summary.exists(), 'Choose a fresh output folder')
    args.out.mkdir(parents=True, exist_ok=True)
    old, data = reference(args.reference), load('Computer', args.cache)
    rows = []
    for method in current.METHODS:
        compare(old, data, method, BASE-1, ORDERS[0], args.lib)
        for i, order in enumerate(ORDERS):
            row = compare(old, data, method, BASE+i, order, args.lib)
            rows.append(row)
            print(row, flush=True)
            save(pairs, rows)
    save(summary, summarize(rows))


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--cache', default='.cache')
    parser.add_argument('--out', type=Path, default=Path('results/ratings14'))
    parser.add_argument('--lib', type=Path)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--reference', type=Path)
    action.add_argument('--audit', action='store_true')
    main(parser.parse_args())
