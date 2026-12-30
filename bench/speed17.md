# Exact nearest neighbors for shared Python solvers

Rebuild [edge_ops.cpp](edge_ops.cpp) to use the optional packed search in
[fast_models.neighbors](fast_models.py). This accelerates both the
training graph and validation or test lookup for MTPL and MMTPL.
It leaves the fit, regularizers, validation rule, prediction kernel and
MATLAB code unchanged.

## Search

Pack the training design by feature. Process each query independently
and accumulate squared distances for 32 training rows at a time, in
increasing feature order for every row. The remaining rows use the same
order. Keep the five smallest squared distances by insertion, then
scan all distances again to emit **all** neighbors no farther than
the fifth squared distance times (1 + 2e-14), in training index order.
Exclude only the matching row index during training. The square root
and kernel weights retain the existing NumPy calculations.

The packed path stores one row of distances and a linear output buffer
in addition to contiguous input copies. It avoids allocating and
partitioning a dense 384-query distance block. A tie expansion beyond
the buffer (eight entries per query averaged across the call) restarts
the entire call in SciPy. No ties are truncated. The time complexity
of the exact search is still proportional to the number of queries,
training rows and features multiplied together.

The dispatcher requires k = 5, at least 128 training rows, at least 24
queries and finite float64 arrays. Other cases keep the SciPy path, as
do older edge libraries without the new entry point. Short grouped
tasks and the separate tree path in [large.py](large.py) are unchanged.
GCC on recent x86-64 Linux systems can dispatch the distance loop to
AVX2 at runtime. Keep floating point contraction disabled for parity.

## Reproduce

From a repository checkout with the v16 commit, follow the
[Python setup](TUNING.md) and [data guide](DATASETS.md). The benchmark
uses the same [validation configurations](refine.py) and
[cases](speed16.py) as the prediction benchmark. Only the edge library
changes between arms. Use fresh output directories and choose an
available logical CPU.

~~~sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
ref=c2f061ab00198254e04669a458788e180035e1d9
build="$(mktemp -d)"
git show "$ref:bench/edge_ops.cpp" > "$build/v16.cpp"
flags="-std=c++17 -O3 -ffp-contract=off -fPIC -shared"
c++ $flags "$build/v16.cpp" -o "$build/v16.so"
for k in edge_ops proximal fast_factor weber
do
    c++ $flags "bench/$k.cpp" -o "$build/$k.so"
done
export MTPL_EDGE_LIB="$build/edge_ops.so" MTPL_PROX_LIB="$build/proximal.so"
export MTPL_FACTOR_LIB="$build/fast_factor.so" MTPL_WEBER_LIB="$build/weber.so"
python bench/speed17.py --check
c++ $flags -DMTPL_SCALAR_EDGES bench/edge_ops.cpp -o "$build/generic.so"
MTPL_EDGE_LIB="$build/generic.so" python bench/speed17.py --check
out=results/speed17
taskset -c 5 python bench/speed17.py --pilot --reference "$build/v16.so" --out "$out/pilot"
taskset -c 5 python bench/speed17.py --reference "$build/v16.so" --out "$out"
python bench/speed17.py --audit --pilot --out "$out/pilot"
python bench/speed17.py --audit --out "$out"
~~~

For normal use, rebuild the edge library and set MTPL_EDGE_LIB.
The reference library is needed only for the comparison. The synthetic
checks exercise both search modes, exact and near ties, duplicates,
large tie expansions, noncontiguous inputs and tails. Use --cache PATH
for data outside .cache.

## Timing and parity

Draw 1,000 rows per task using seeds 1712700 through 1712707. MTPL uses
600 training rows and 200 validation rows. MMTPL uses 700 and 200.
The SARCOS_full case samples the larger source. All three workloads
use the original validation grids. After a discarded warm-up pair per
case, alternate the first library across seeds and within each seed.

- **prepare** measures Fold construction including centering, RF1
  input clipping when applicable, building the training graph and
  looking up validation neighbors.
- **grid** includes preparation plus every initializer, full fit,
  validation prediction, RMSE and selection. Both measurements use
  process CPU time. Data loading, splitting, the initial partition
  transform, parity checks and writing files are outside both timers.

The one-pass pilot showed timing variability. The main comparison
therefore uses four repetitions per seed, each library first twice.
Group consecutive rows in pairs.csv by method, source and seed.
Compute each arm's per-seed median, then report the median across
eight seeds, the ratio of the v16 median to the v17 median, and
the number of faster v17 seeds. The pilot reuses these same splits.

Compare graph indices and weights, validation query arrays, objective
histories and predictions byte for byte, then compare every RMSE and
choice. The offline audit checks agreement of the recorded digests
and scores, first-minimum selection, coverage, timing consistency and
summary reconstruction. The digests cannot recover the raw arrays.
These experiments compare runtime at fixed predictions. They do not
evaluate held-out accuracy.

## Observed CPU times

On Linux x86-64 with GCC 14.2, single-threaded BLAS and one pinned
logical CPU, the balanced four-pass comparison gave these median
times in milliseconds. Each v16 / v17 pair uses the same fold.

| Workload | Preparation v16 / v17 | Speedup | Grid v16 / v17 | Speedup | Faster grids |
|---|---:|---:|---:|---:|---:|
| MTPL SARCOS | 101.35 / 47.16 | 2.149× | 634.52 / 567.22 | 1.119× | 5/8 |
| MMTPL SARCOS_full subset | 23.77 / 12.07 | 1.969× | 252.41 / 244.35 | 1.033× | 4/8 |
| MMTPL RF1 | 51.63 / 24.02 | 2.149× | 190.29 / 162.15 | 1.174× | 7/8 |

Preparation improved on all 24 folds. The overall MMTPL SARCOS
time was close to unchanged and varied with load. The one-pass
pilot measured 0.899× on that grid. The other pilot grid ratios
were 1.252× for MTPL SARCOS and 1.139× for MMTPL RF1. All graph,
query, loss and prediction arrays matched between the two arms.
Each pass covered 92,800 validation predictions across 64 trials
and 24 choices, with the same data reused for timing repetitions.
