"""Check exact v10 parity and time entire multiple-trial holdouts on CPU.

Run from the repository root with the native libraries as in TRANSFER.md.
Use identical library paths and a trusted v10 checkout in both workers.

    export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
    mkdir v10_ref
    git archive 3427319cd6a8f329a2e285f7b4955a955e366278 bench | tar -x -C v10_ref
    python bench/check_pipeline.py --v10 v10_ref/bench --out results/eff
    python bench/check_pipeline.py --v10 v10_ref/bench --out results/eff --components
    python bench/check_pipeline.py --audit results/eff

Omit --out for synthetic checks alone. Add --cache PATH for cached data.
The two Python interpreters run serially. Each keeps only the source
dataset in memory across calls. The timed run includes partitioning,
preprocessing, all fitting and validation, selection, refitting where
applicable, prediction and metrics. It excludes imports, I/O, process
startup and the parity comparison. MTPL uses all four mt_ratings arms.
MMTPL runs the complete shared grid and TPE comparison in tune_transfer.
CPU ratios include those choices and are not specific to a single solver.
The optional --components run times the changed graph and query construction
on Computer, and a cached residual-direction update on Parkinsons. Component
times cover eight calls. They exclude data preparation and model fitting.
"""
from argparse import ArgumentParser
from contextlib import contextmanager
import json
from pathlib import Path
from statistics import median
import subprocess
import sys
from time import process_time_ns

CASES = (('MTPL', 'Computer'), ('MMTPL', 'Computer'), ('MMTPL', 'Parkinsons'))
SEED, PAIRS, BATCH = 1141010, 10, 8


def synthetic():
    import numpy as np
    from fast_models import Graph, queries
    from rating_prior import prepare, plans
    import voice_prior
    from residual_step import voice_direction

    rng = np.random.default_rng(711)
    output = []
    # Include boundary ties, repeated rows, one held-out row per task,
    # task counts below the batching threshold and shared inputs.
    for t, n, m in [(7, 8, 4), (8, 2, 3), (19, 13, 1), (12, 25, 5)]:
        x = [rng.integers(0, 3, (n, 4)).astype(float) for _ in range(t)]
        y = [rng.normal(size=n) for _ in x]
        for a in x:
            a[:, -1] = 1.
        for method in ('MTPL', 'MMTPL'):
            for train in (x, [x[0]]*t):
                g = Graph(train, y, method)
                test = [v[:m] for v in train]
                output.extend([g.i, g.j, g.w, *queries(g, test)])
        study, _ = prepare(x, y, x)
        for p in plans()[:3]:
            output.extend(study.initialize(p))
    from dataclasses import replace
    xs = [np.column_stack((rng.normal(size=(n, 16)), np.ones(n))) for n in (18, 29, 24)]
    study = voice_prior.VoicePrior(xs, [rng.normal(size=len(x)) for x in xs])
    plan = next(voice_prior.plans())
    from slope_search import Profile, initial
    # The voice slope lookup needs only the first element of the cache pair.
    output.extend(initial(study, Profile(replace(plan, residual=0.), 1., .25), {}))
    for gain in (0., .5, 0., 1.):
        a, b = study.initialize(replace(plan, residual=gain))
        output.extend((a, b))
    g = study.g
    output.extend(voice_direction(g, g.y, a[g.task], {}, .5))
    return output


def component(raw, method, name, seed):
    """Use independent training states and verify the last call in each batch."""
    from hashlib import sha256
    import numpy as np
    from controlled import provider
    from fast_models import Graph, queries
    from repeated import partition
    from residual_step import voice_direction

    if name == 'Computer':
        x, y = partition(*raw, name, method, seed)

        def run():
            g = Graph(x[0], y[0], method)
            return (g.i, g.j, g.w, *queries(g, x[1]), *queries(g, x[2]))
    else:
        mod = provider(name)
        x, y = partition(*mod.transform(raw), name, method, seed)
        state, _ = mod.prepare(x[0], y[0], x[1])
        g = state.g
        factors = state.prior[g.task]
        cache = {}

        def run():
            return voice_direction(g, g.y, factors, cache, .5)

    run()  # Warm the cached smoother before measuring the direction.
    t = process_time_ns()
    for _ in range(BATCH):
        result = run()
    elapsed = process_time_ns()-t
    return elapsed, [(v.shape, v.dtype.str, sha256(v.tobytes()).hexdigest()) for v in result]


def serve(path, cache):
    # Import each revision in a separate interpreter to keep caches,
    # relative peer imports and accelerated bindings independent.
    sys.path.insert(0, str(path.resolve()))
    import numpy as np
    from repeated import load
    import mt_ratings
    import tune_transfer
    data = {}
    for line in sys.stdin:
        method, name, seed, parts = json.loads(line)
        if method == 'check':
            payload = synthetic()
            elapsed = 0
        else:
            if name not in data:
                data[name] = load(name, cache)
            raw = data[name]
            if parts:
                elapsed, payload = component(raw, method, name, seed)
            else:
                t = process_time_ns()
                payload = (mt_ratings.run(raw, seed) if method == 'MTPL'
                           else tune_transfer.run(raw, name, seed))
                elapsed = process_time_ns()-t
        print(json.dumps([elapsed, payload], allow_nan=False,
                         default=lambda v: np.asarray(v).tolist()), flush=True)


@contextmanager
def worker(path, cache):
    cmd = [sys.executable, str(Path(__file__).resolve()), '--worker', str(path), '--cache', cache]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as proc:
        try:
            yield proc
        finally:
            proc.stdin.close()


def pair(workers, method, name, seed, reverse, parts=False):
    raw, times = [], {}
    for version in (('v11', 'v10') if reverse else ('v10', 'v11')):
        proc = workers[version]
        print(json.dumps([method, name, seed, parts]), file=proc.stdin, flush=True)
        line = proc.stdout.readline()
        if not line:
            raise RuntimeError(f'{version} worker failed')
        times[version], record = json.loads(line)
        raw.append(record)
    if raw[0] != raw[1]:
        raise ValueError(f'Changed results on {method} {name} {seed}')
    return times


def summarize(rows):
    a, b = [[int(r[k])/1e9 for r in rows] for k in ('v10_ns', 'v11_ns')]
    return dict(pairs=len(a), v10_s=median(a), v11_s=median(b), speedup=median(a)/median(b),
                wins=sum(x < y for x, y in zip(b, a, strict=True)))


def audit(folder, prefix):
    from audit_tuning import check, read
    records, summary = [read(folder/(prefix+s+'.csv')) for s in ('pairs', 'summary')]
    check(len(records) == len(CASES)*PAIRS and len(summary) == len(CASES), 'Incomplete log')
    for k, (method, name) in enumerate(CASES):
        block = records[k*PAIRS:(k+1)*PAIRS]
        for i, r in enumerate(block):
            check((r['method'], r['dataset']) == (method, name), 'Case mismatch')
            check(int(r['seed']) == SEED+i and r['first'] == ('v11' if i % 2 else 'v10'),
                  'Seed or order mismatch')
            check(min(int(r['v10_ns']), int(r['v11_ns'])) > 0 and r['equal'] == '1', 'Timing or parity')
        expected = dict(method=method, dataset=name, **summarize(block))
        check({k: str(v) for k, v in expected.items()} == summary[k], 'Wrong summary')
    scope = 'component' if prefix else 'end-to-end'
    print(f'Checked {len(records)} paired {scope} CPU timings and {len(summary)} summaries.')


def benchmark(args):
    from tune import save
    current = Path(__file__).resolve().parent
    prefix = 'component_' if args.components else ''
    if args.v10.resolve() == current or not (args.v10/'fast_models.py').is_file():
        raise ValueError('Expected a distinct reference bench directory')
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        if any((args.out/(prefix+n+'.csv')).exists() for n in ('pairs', 'summary')):
            raise FileExistsError('Choose fresh output paths')
    with worker(args.v10, args.cache) as old, worker(current, args.cache) as new:
        workers = {'v10': old, 'v11': new}
        pair(workers, 'check', '', 0, False)
        print('Synthetic graph, query, rating prior, voice initialization and direction matched.',
              flush=True)
        if not args.out:
            return
        measurements, stats = [], []
        for method, name in CASES:
            block = []
            # A discarded warm pair includes any first-load costs.
            pair(workers, method, name, SEED-1, True, args.components)
            for i in range(PAIRS):
                times = pair(workers, method, name, SEED+i, i % 2, args.components)
                block.append(dict(method=method, dataset=name, seed=SEED+i,
                                  first='v11' if i % 2 else 'v10', equal=1,
                                  v10_ns=times['v10'], v11_ns=times['v11']))
                print(method, name, i+1, flush=True)
            measurements.extend(block)
            stats.append(dict(method=method, dataset=name, **summarize(block)))
            print(stats[-1], flush=True)
        save(args.out/(prefix+'pairs.csv'), measurements)
        save(args.out/(prefix+'summary.csv'), stats)
    audit(args.out, prefix)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--worker', type=Path, help='internal reference or current bench directory')
    action.add_argument('--v10', type=Path)
    action.add_argument('--audit', type=Path)
    parser.add_argument('--components', action='store_true')
    parser.add_argument('--out', type=Path)
    parser.add_argument('--cache', default='.cache')
    args = parser.parse_args()
    if args.worker:
        serve(args.worker, args.cache)
    elif args.audit:
        audit(args.audit, '')
        if (args.audit/'component_summary.csv').exists():
            audit(args.audit, 'component_')
    else:
        benchmark(args)
