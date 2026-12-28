# Faster Weber prediction for MTPL and MMTPL

For each query, the predictor finds a weighted geometric median of the
neighboring **coefficient vectors** and then takes its inner product with
the query. [The optional C++ library](weber.cpp) keeps one query at a
time. Its ABI and the `MTPL_WEBER_LIB` switch are unchanged.

Three cases reduce the work in the native iteration.

- If all coefficients coincide, keep the rounded initial weighted mean
  whenever the usual distance test would classify every point as a hit.
- If only the final coefficient varies, check that the current iterate
  matches all fixed coordinates exactly. From that point onward those
  coordinates have zero force, so iterate only on the last coordinate.
  Local intercept starts often satisfy this condition.
- With five neighbors, accumulate the five squared distances in parallel
  within a single thread. The order of additions in each distance and in
  each force component is preserved. Other neighborhood sizes, including
  ties at the fifth neighbor, retain the variable-length reduction.

Each native query still gets at most 60 iterations. The coincidence
threshold is squared distance 1e−24 and the movement threshold is 1e−10.
The NumPy fallback has its existing separate stopping rule. Comparisons
here are between the two native versions.

## Offline check

Use the [Python dependencies](TUNING.md) and a C++17 compiler on Linux.
Run from the repository root. Avoid fast-math and use identical compiler
flags on both libraries.

~~~sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
c++ -std=c++17 -O3 -ffp-contract=off -fPIC -shared bench/weber.cpp -o weber.so
export MTPL_WEBER_LIB="$PWD/weber.so"
python bench/check_weber.py
~~~

The standalone test compares a scalar implementation with the native
predictions for one, five and variable numbers of neighbors, equal
slopes, coincident vertices and several feature counts.

## Paired CPU timing

The baseline is the [v6 implementation](https://github.com/futuresun912/MTPL/blob/77d19c059c3683361fba1681f8a500d7c9b30d51/bench/weber.cpp).
Use a checkout that contains this commit. For the same coefficient
preparation as the accelerated runs, first build and export the edge,
coefficient and factor libraries in [fast_factor.md](fast_factor.md).
Both prediction arms use exactly the same coefficient arrays.

~~~sh
git show 77d19c059c3683361fba1681f8a500d7c9b30d51:bench/weber.cpp > weber_v6.cpp
c++ -std=c++17 -O3 -ffp-contract=off -fPIC -shared weber_v6.cpp -o weber_v6.so
python bench/check_weber.py --reference "$PWD/weber_v6.so" --out results/weber
python bench/check_weber.py --audit results/weber
~~~

Choose an empty output directory. Use `--cache PATH` for an existing
[data cache](DATASETS.md). Seed 100270 defines a training fold and
validation queries per dataset. MMTPL uses Computer, Parkinsons and WQ.
MTPL uses School. These fixed timing controls use a ridge start with
residual intercepts, a full fit and a global-only fit. The fits use at
most three outer steps with two inner updates. No responses from the
validation or test sets enter the benchmark.

Discard one warm-up pair, then alternate the execution order for seven
pairs. Times cover one call to `native_predict`, including wrapper costs,
averaged over five calls per arm in each pair. Training, neighbor
construction and search are outside this interval. Each pair compares
the two outputs at absolute and relative tolerance 1e−12.

`pairs.csv` records process CPU seconds and maximum absolute differences.
`summary.csv` divides the reference median time by the current median
and counts strict timing wins for the current code. Check both summaries
and individual pairs because shared CPU load can affect short timings.
The audit rebuilds these statistics from recorded pairs without loading
data or native libraries. A speedup here concerns prediction alone.
