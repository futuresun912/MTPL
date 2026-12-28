"""Check v11 parity and time unchanged workflows. See speed12.md."""
from argparse import ArgumentParser
from contextlib import contextmanager
import json
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
from time import process_time_ns

from audit_tuning import check, read

CASES = (('MTPL', 'Computer'), ('MMTPL', 'Computer'), ('MMTPL', 'Parkinsons'))
FIRST, PAIRS, BATCH = 1241010, 8, 8
PARTS = CASES + (('midrank', 'Parkinsons'),)


def synthetic():
    """Compare scalar midranks and geometric medians to the current code."""
    import numpy as np
    from check_weber import scalar
    from fast_models import native_predict
    from mt_search import voice_features

    rng = np.random.default_rng(120)
    output = []
    for n in (1, 3, 25, 140, 156):
        for d in (4, 5, 14, 17, 65):
            for x in (rng.integers(-3, 3, (n, d)), rng.normal(size=(n, d))):
                for dtype in (np.float32, np.float64):
                    train, test = x.astype(dtype), rng.normal(size=(7, d)).astype(dtype)
                    train[:, -1] = test[:, -1] = 1.
                    a, b = voice_features([train], [test], True)
                    output.extend([a[0], b[0]])
    for d in (1, 14, 15, 17):
        for tail in range(4):
            # Mixed convergence, a tie with >5 neighbors, and interleaved
            # constant slopes. Full groups and all scalar tails are covered.
            count = [5]*5+[7, 2, 5, 5, 5, 5, 5, 5]+[5]*tail
            owner = np.repeat(np.arange(len(count)), count)
            idx = np.arange(len(owner))
            theta = rng.normal(size=(len(owner), d))
            mass = rng.uniform(.2, 1., size=len(owner))
            theta[owner == 0] = 0.
            theta[owner == 0, 0] = [-2., 0., 0., 0., 2.]
            mass[owner == 0] = 1.
            theta[owner == 1] *= 1e-13
            theta[owner == 7, :-1] = 1.
            theta[owner == 8] = 4.
            theta[owner == 9] *= 1e5
            q = rng.normal(size=(len(count), d)), owner, idx, mass
            pred = native_predict(theta, q)
            if os.environ.get('MTPL_WEBER_LIB'):
                np.testing.assert_array_equal(pred, scalar(theta, q))
            output.append(pred)
    return output


def component(method, name, seed, states, raw):
    """Time a repeated operator on one fixed, training-only fit."""
    from hashlib import sha256
    import numpy as np
    from controlled import provider
    from fast_models import native_predict, queries
    from mt_ratings import Ratings, plans
    from mt_search import voice_features
    from repeated import partition
    from residual_step import grid
    from transfer_step import fit_full

    key = method, name
    if key not in states:
        mod = provider(name)
        data = mod.transform(raw) if name == 'Parkinsons' else raw
        x, y = partition(*data, name, 'MTPL' if method == 'MTPL' else 'MMTPL', seed)
        if method == 'midrank':
            def run():
                return np.vstack(sum(voice_features(x[0], x[1], True), []))
        else:
            if method == 'MTPL':
                study = Ratings(x[0], y[0], x[1])
                profile = next(p for arm, _, p in plans() if arm == 'svd')
                theta, _ = study.model(profile, 'svd')
                q = study.q
            else:
                study, val = mod.prepare(x[0], y[0], x[1])
                theta, _ = fit_full(study, next(grid(name)), {})
                q = queries(study.g, val)

            def run():
                return native_predict(theta, q)
        states[key] = run
    run = states[key]
    start = process_time_ns()
    for _ in range(BATCH):
        value = run()
    elapsed = process_time_ns()-start
    return elapsed, (value.shape, value.dtype.str, sha256(value.tobytes()).hexdigest())


def serve(path, cache):
    # Keep each revision's imports and library handle in its own process.
    sys.path.insert(0, str(path.resolve()))
    import numpy as np
    from repeated import load
    import mt_ratings
    import tune_transfer
    data, states = {}, {}
    for line in sys.stdin:
        method, name, seed, parts = json.loads(line)
        if method == 'check':
            elapsed, result = 0, synthetic()
        else:
            if name not in data:
                data[name] = load(name, cache)
            raw = data[name]
            if parts:
                elapsed, result = component(method, name, seed, states, raw)
            else:
                start = process_time_ns()
                result = (mt_ratings.run(raw, seed) if method == 'MTPL' else
                          tune_transfer.run(raw, name, seed))
                elapsed = process_time_ns()-start
        print(json.dumps([elapsed, result], allow_nan=False,
                         default=lambda a: np.asarray(a).tolist()), flush=True)


@contextmanager
def worker(path, library, cache):
    args = [sys.executable, str(Path(__file__).resolve()), '--worker', str(path), '--cache', cache]
    env = os.environ.copy()
    if library:
        env['MTPL_WEBER_LIB'] = str(library)
    with subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          env=env, text=True) as process:
        try:
            yield process
        finally:
            process.stdin.close()


def pair(workers, method, name, seed, reverse, parts=False):
    results, elapsed = [], {}
    for version in (('v12', 'v11') if reverse else ('v11', 'v12')):
        proc = workers[version]
        print(json.dumps([method, name, seed, parts]), file=proc.stdin, flush=True)
        response = proc.stdout.readline()
        check(response, f'{version} worker failed')
        elapsed[version], payload = json.loads(response)
        results.append(payload)
    check(results[0] == results[1], f'Changed output on {method} {name} {seed}')
    return elapsed


def summarize(rows):
    old, new = [[int(row[key])/1e9 for row in rows] for key in ('v11_ns', 'v12_ns')]
    return dict(pairs=len(rows), v11_s=median(old), v12_s=median(new),
                speedup=median(old)/median(new),
                wins=sum(b < a for a, b in zip(old, new, strict=True)))


def prefix_for(parts, pinned, same_core):
    if parts:
        return 'component_'
    if same_core:
        return 'same_core_'
    return 'pinned_' if pinned else ''


def audit(folder, parts=False, pinned=False, same_core=False):
    prefix = prefix_for(parts, pinned, same_core)
    cases = PARTS if parts else CASES
    pairs = 4 if pinned else PAIRS
    records, summaries = [read(folder/(prefix+name)) for name in ('pairs.csv', 'summary.csv')]
    check(len(records) == len(cases)*pairs and len(summaries) == len(cases), 'Incomplete output')
    for j, (method, name) in enumerate(cases):
        rows = records[j*pairs:(j+1)*pairs]
        for i, r in enumerate(rows):
            check((r['method'], r['dataset']) == (method, name), 'Case mismatch')
            check(int(r['seed']) == (FIRST if parts else FIRST+i) and
                  r['first'] == ('v12' if i % 2 else 'v11'), 'Wrong seed or order')
            if parts:
                check(int(r['pair']) == i+1 and int(r['batch']) == BATCH, 'Wrong batch')
            check(r['equal'] == '1' and min(int(r['v11_ns']), int(r['v12_ns'])) > 0,
                  'Parity or timing mismatch')
        expected = dict(method=method, dataset=name, **summarize(rows))
        check({k: str(v) for k, v in expected.items()} == summaries[j], 'Damaged summary')
    scope = 'component batches' if parts else 'workflows'
    print(f'Checked {len(records)} paired {scope} and {len(summaries)} {prefix}summaries.')


def benchmark(args):
    from tune import save
    current = Path(__file__).resolve().parent
    parts, pinned, same_core = args.components, args.pinned, args.same_core
    prefix = prefix_for(parts, pinned, same_core)
    lib = os.environ.get('MTPL_WEBER_LIB')
    check(args.v11.resolve() != current and (args.v11/'mt_search.py').is_file(),
          'Use a distinct v11 bench directory')
    check(bool(lib) == bool(args.reference), 'Use both Weber libraries or neither')
    pairs = 4 if pinned else PAIRS
    if pinned or same_core:
        check(not parts and hasattr(os, "sched_getaffinity") and len(os.sched_getaffinity(0)) == 1,
              "Bind both workers to one logical CPU with taskset")
    if lib:
        check(not os.path.samefile(lib, args.reference), 'Use different builds')
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        check(not any((args.out/(prefix+f)).exists() for f in ('pairs.csv', 'summary.csv')),
              'Choose fresh paths')
    with worker(args.v11, args.reference, args.cache) as old, worker(current, lib, args.cache) as new:
        workers = dict(v11=old, v12=new)
        pair(workers, 'check', '', 0, False)
        print('100 rank and 16 query cases matched v11.', flush=True)
        if not args.out:
            return
        records, summaries = [], []
        for method, name in (PARTS if parts else CASES):
            pair(workers, method, name, FIRST if parts else FIRST-1, True, parts)
            rows = []
            for i in range(pairs):
                seed = FIRST if parts else FIRST+i
                t = pair(workers, method, name, seed, i % 2, parts)
                rows.append(dict(method=method, dataset=name, seed=seed,
                                 **(dict(pair=i+1, batch=BATCH) if parts else {}),
                                 first='v12' if i % 2 else 'v11', equal=1,
                                 v11_ns=t['v11'], v12_ns=t['v12']))
                print(method, name, i+1, flush=True)
            records.extend(rows)
            summaries.append(dict(method=method, dataset=name, **summarize(rows)))
            print(summaries[-1], flush=True)
        save(args.out/(prefix+'pairs.csv'), records)
        save(args.out/(prefix+'summary.csv'), summaries)
    audit(args.out, parts, pinned, same_core)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--worker', type=Path, help='internal source directory')
    action.add_argument('--v11', type=Path)
    action.add_argument('--audit', type=Path)
    parser.add_argument('--reference', type=Path, help='v11 Weber library')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--components', action='store_true')
    mode.add_argument('--pinned', action='store_true', help='4-pair same-CPU diagnostic')
    mode.add_argument('--same-core', action='store_true', help='8-pair same-CPU repeat')
    parser.add_argument('--cache', default='.cache')
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    if args.worker:
        serve(args.worker, args.cache)
    elif args.audit:
        audit(args.audit)
        for tag in ('component', 'pinned', 'same_core'):
            if any((args.audit/f'{tag}_{name}.csv').exists() for name in ('pairs', 'summary')):
                audit(args.audit, parts=tag == 'component', pinned=tag == 'pinned',
                      same_core=tag == 'same_core')
    else:
        benchmark(args)
