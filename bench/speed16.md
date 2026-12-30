# Faster native prediction on SARCOS and RF1

[weber.cpp](weber.cpp) now uses the [four-query AVX kernel](speed12.md)
at 22 and 65 coordinates including the intercept. These widths cover
SARCOS for MTPL and MMTPL, and RF1 for MMTPL. The existing widths 14
and 17 remain enabled. Each lane keeps its own stopping decisions and
the same summation order over features and neighbors. The dispatcher
passes the result of its exact slope comparison into the scalar solver,
so it need not compare slopes twice on constant-slope inputs.

The scalar solver handles extra neighbors at ties, equal slopes,
partial batches, other widths and machines without the AVX path.
The library interface, fit, thresholds and [prediction rule](weber.md)
stay the same. This optimization applies to callers of
`fast_models.native_predict` with `MTPL_WEBER_LIB` set, including
the prediction stage of [large.py](large.py). MATLAB and the NumPy
fallback are unchanged.

## Reproduce

Run from the repository root on Linux with the [Python dependencies](TUNING.md)
and [data cache](DATASETS.md). Use a checkout containing the v15 commit
and GCC 10 or later on x86-64 for the AVX path. Keep contraction disabled
and avoid fast-math. Both arms use identical compiler options and the
same edge, proximal and factor libraries.

~~~sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
ref=caeca9a0aeff929a1f93429c5f1ad2c70acb4e57
build="$(mktemp -d)"
git show "$ref:bench/weber.cpp" > "$build/v15.cpp"
flags="-std=c++17 -O3 -ffp-contract=off -fPIC -shared"
c++ $flags "$build/v15.cpp" -o "$build/v15.so"
for kernel in edge_ops proximal fast_factor weber
do
    c++ $flags "bench/$kernel.cpp" -o "$build/$kernel.so"
done
export MTPL_EDGE_LIB="$build/edge_ops.so" MTPL_PROX_LIB="$build/proximal.so"
export MTPL_FACTOR_LIB="$build/fast_factor.so" MTPL_WEBER_LIB="$build/weber.so"
python bench/speed16.py
c++ $flags -DMTPL_SCALAR_WEBER bench/weber.cpp -o "$build/scalar.so"
MTPL_WEBER_LIB="$build/scalar.so" python bench/speed16.py
out=results/speed16
taskset -c 5 python bench/speed16.py --reference "$build/v15.so" --out "$out"
python bench/speed16.py --audit "$out"
~~~

Choose an allowed logical CPU and a fresh output folder. Use
`--cache PATH` for a cache outside `.cache`. Without benchmark arguments
the script compares the current library against a direct scalar
implementation, including mixed convergence, exact hits, ties,
strided arrays, all tail lengths and adjacent feature widths.

## Interpretation

Each seed takes 1,000 rows per task, using [partition](repeated.py).
MTPL uses the small SARCOS source with task-specific permutations.
MMTPL samples from SARCOS_full and RF1 with shared permutations across
outputs. Both methods allocate 20% to validation. No test targets are
scored. These are timing controls on subsets of the data.

After one discarded warm-up pair per case, seeds 1612700 through
1612707 alternate which library runs first. Both arms run in the same
process on the same fold and initial factors. They fit the full model
at every [refinement grid](refine.py) point and select the first
minimum validation RMSE. SARCOS uses three tangent starts and RF1
uses two ridge starts. MMTPL uses p = 1.

- `predict` sums process CPU time spent in `native_predict` over the grid.
- `grid` includes fitting, prediction, metrics and selection. The two
  arms share data loading, preprocessing, graph construction, query
  lookup and initialization outside this timer.
- Every pair must match on the raw prediction bytes at every trial,
  every validation RMSE and the selected trial. The offline audit
  verifies recorded digest and score agreement, first minima, coverage,
  timing consistency and summaries. It cannot recover the predictions
  from their hashes.

The summary reports median seconds by version, the v15 median divided
by the v16 median, and the count of strict timing wins for v16. Both
CPU load and the fraction of queries with exactly five neighbors can
affect these measurements. The speedups concern these validation
workloads and say nothing about predictive gains.
