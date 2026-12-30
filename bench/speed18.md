# Reusing distances in tangent warm starts

The SARCOS initializer fits an RBF ridge model to the training residuals.
A change of kernel width or ridge penalty requires a new linear solve.
It can reuse the squared distances between training inputs. This
optimization applies to both [MTPL](../MTPL/) and [MMTPL](../MMTPL/)
in [refine.Fold](refine.py), including its use by the tuning code.

## Implementation and resource limits

[initializers.TangentDistances](initializers.py) stores a copy of each
eligible training design without the intercept, plus its squared distance
matrix. On a cache hit it verifies the design dtype, shape and values.
It exponentiates a separate scaled array for every candidate, so changing
a width does not overwrite the cache. Consecutive tasks sharing one
design still share the same Cholesky factor within a trial. Responses
and validation rows never enter the distance cache.

The default payload limit is 32 MiB per fold. Pass
`distance_bytes=0` to `refine.Fold` to disable caching or set a smaller
limit in bytes for concurrent folds. If a design would exceed the
remaining allowance, the initializer computes its distances directly
and converts the result to the kernel in place. Existing direct calls
to `tangent_start` keep that uncached behavior. The limit does not
include array headers, the graph or temporary arrays for the RBF solve.
The dense kernel requires quadratic space and Cholesky still requires
cubic work in the number of training rows. For manual calls use
`distances=TangentDistances(32*1024**2)` and reuse the same instance
within a fold. Use one cache per worker.

Because the RBF matrix is symmetric, its contiguous copy can be viewed
transposed for the Fortran-order Cholesky solve. The code checks the
factor for finite values once, then checks each residual vector before
solving. It keeps the original matrix products, rank projection, solver,
graph and prediction rule.

## Matched comparison

[speed18.py](speed18.py) compares the two Python modules in commit
`049b0bd38ff4e7a76db6c9b09ca6c4942a2cd38a` with the current modules.
The checker verifies both reference files against their recorded SHA-256
values before loading them. All native libraries and other imports stay
the same between arms.

The default study samples 500 rows per task. MTPL uses the SARCOS source
with independent permutations for seven tasks. MMTPL samples the larger
SARCOS_full source with a common permutation. The respective training
sizes are 300 and 350. Both validate on 100 rows per task. Seeds 1812700
through 1812707 follow a discarded warm-up pair. Each seed runs twice
in opposite orders, with a fresh fold for every arm. The three validation
candidates use the original settings in [refine.trials](refine.py).

- **init** sums CPU time spent in the three calls to initialize.
- **grid** includes fold construction, initialization, complete model fits,
  validation prediction, metrics and model selection. It excludes loading
  and splitting data, checking parity and writing logs.

The comparison requires byte-identical graph and query arrays, initial
factors, loss histories and validation predictions, and equal scores
and choices. Each pass covers 33,600 validation predictions. The second
pass repeats the same observations for timing. This experiment measures
efficiency at fixed outputs. It does not measure held-out accuracy.

## Reproduce

Start at the repository root with the [data cache](DATASETS.md) ready.
Use the four native libraries and single-thread settings in
[speed17.md](speed17.md) for the recorded comparison. Pick an available
logical CPU and a fresh output directory.

~~~sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
ref=049b0bd38ff4e7a76db6c9b09ca6c4942a2cd38a
old="$(mktemp -d)"
for file in initializers.py refine.py
do
    git show "$ref:bench/$file" > "$old/$file"
done
out=results/speed18
python bench/speed18.py --check
taskset -c 8 python bench/speed18.py --reference "$old" --out "$out"
python bench/speed18.py --audit --out "$out"
python bench/speed18.py --replay --out "$out"
~~~

The synthetic test covers mutated and noncontiguous designs, cache limits,
shared training inputs, finite-value checks and agreement of initial
factors and control predictions. Offline audit needs only the CSVs and
Python dependencies. It checks the order, timing bounds, memory accounting,
digests, scores, selection and summary. Replay uses the original data
and numerical environment to refit the first seed of each method and
check its digest. To use 1,000 rows instead, pass `--limit 1000` to
the experiment, audit and replay with a new output directory.

## Observed CPU times

On a Linux x86-64 machine with one pinned logical CPU and other
experiments running concurrently, the two-pass comparison gave the
following median CPU times in milliseconds. For each arm, first take
the median of the two runs for each seed, then the median across the
eight seeds. Speedup divides the v17 median by the v18 median.

| Method and source | Phase | v17 ms | v18 ms | Speedup | Faster seeds |
|---|---|---:|---:|---:|---:|
| MTPL SARCOS | Initialization | 368.26 | 298.78 | 1.233× | 6/8 |
| MTPL SARCOS | Full grid | 636.50 | 533.37 | 1.193× | 7/8 |
| MMTPL SARCOS_full subset | Initialization | 138.19 | 138.75 | 0.996× | 4/8 |
| MMTPL SARCOS_full subset | Full grid | 253.18 | 253.35 | 0.999× | 5/8 |

For MTPL there were seven different designs, so reuse reduced the
number of squared-distance matrices built from 21 to 7 across the
grid, retaining 5,392,800 bytes. For MMTPL there was already one
shared design per trial. The new cache reduced the count from 3 to
1, retaining 1,038,800 bytes. MMTPL timings were effectively unchanged.
Times vary with machine load. Compare within this paired benchmark
only, since the v17 neighbor study used larger samples.
