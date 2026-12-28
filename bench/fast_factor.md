# Optional CPU factor updates for MTPL and MMTPL

The batched Python solver can delegate the A update and the loss residual to a
single-threaded C++ library. Its entry point is `fast_models.fit`. The original
NumPy and SciPy code runs when `MTPL_FACTOR_LIB` is unset. The [edge](PAIRED.md)
and [coefficient](ROBUST.md) kernels have independent switches. The MATLAB
functions and the shared-design solver in `large.py` use their existing paths.

## Build and check

Run from the repository root with a C++17 compiler on Linux. The
[Python requirements](TUNING.md) apply. For a standalone numerical check,
only the factor library is needed.

~~~sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
c++ -std=c++17 -O3 -ffp-contract=off -fPIC -shared bench/fast_factor.cpp -o factor.so
export MTPL_FACTOR_LIB="$PWD/factor.so"
python bench/fast_factor_check.py
~~~

The offline checks exercise equal and unequal task sizes, tied graph
neighbors, noncontiguous arrays, zero loadings, multiple latent dimensions,
both MMTPL exponents, continuation and all three model restrictions. They
compare residuals and individual factor updates, then compare the returned
coefficients and accepted objective history. A mismatch in the number of
accepted iterations fails the check.

## Computation

For MMTPL, the kernel computes the product of each feature vector and
its combined global and local loadings one row at a time. It accumulates
the diagonal majorizer alongside the first gradient. Each feature retains
one common step size and one group shrinkage multiplier across tasks.
The update takes O(Td) working memory for T tasks and d features.

For MTPL, a sample contributes one outer product to its task's basis
gradient. The kernel uses the same shared basis, task deviations and
per-task step sizes as the Python code. Ranks 3, 5 and 7 use compile-time
inner loop bounds. Other ranks use a runtime bound. The update takes
O(TdK) working memory for rank K.

These memory bounds exclude the inputs, returned arrays and any C-order
conversion at the Python boundary. The objective path produces an
N-element residual vector and leaves the sum of squares, penalties, step
acceptance, stopping and retries in Python. Floating-point reduction order
can differ from NumPy or BLAS. Check trajectories on new data before
assuming equivalent stopping behavior.

## Paired CPU benchmark

To compare with the preceding accelerated version, enable both existing
kernels as well. Use a fresh output directory.

~~~sh
c++ -std=c++17 -O3 -ffp-contract=off -fPIC -shared bench/edge_ops.cpp -o edges.so
c++ -std=c++17 -O3 -ffp-contract=off -fPIC -shared bench/proximal.cpp -o prox.so
export MTPL_EDGE_LIB="$PWD/edges.so" MTPL_PROX_LIB="$PWD/prox.so"
python bench/fast_factor_check.py --out results/speed --repeats 7 --batch 3
~~~

Each arm uses the same training split, graph, initial factors, penalties
and three outer iterations with two inner steps. Only the factor library
is toggled. The six settings follow `check_proximal.py`. They are fixed
timing controls, independent of the prediction experiments. Pass
`--cache PATH` to point to a prepared [data cache](DATASETS.md).

One warm-up pair is discarded. Execution order alternates for the
remaining pairs. Each arm averages process CPU seconds over three full
fits and separately times fifteen A updates at the initial coefficients.
Every pair checks the last returned sample coefficients, objective history
and standalone A update at relative tolerance 1e-9 and absolute tolerance
1e-10. Timing excludes graph construction, initialization, validation,
search and prediction. This benchmark measures fitting cost at fixed
settings. It does not measure total training and tuning time.

`pairs.csv` records per-call seconds in each paired block. In `summary.csv`,
`fit_speedup` and `factor_speedup` divide the reference median by the
corresponding native median. The win counts report how many pairs had
lower CPU time with the new library. Check both quantities and inspect
the paired times on shared machines, where the ratios can vary materially.
