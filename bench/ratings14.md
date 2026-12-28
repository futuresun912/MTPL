# Computer validation reuse and optional covariance solver

The default [four-fold ratings study](ratings13.md) now reuses the
uncalibrated predictions already made for each student's unrated
catalogue. Only the native per-query Weber solver and exact attribute
matches qualify. The NumPy solver still predicts all validation rows
together because its stopping rule uses the batch. Corrected coefficients
always get fresh predictions. The validation loop computes just the
weighted mean of task RMSEs in the same order as the original scorer.
All test metrics, 14 profiles and the MTPL refit remain in place.

The optional CPU library below affects only the 14-column Computer
posterior in `ratings12.py`, including its use in `tune12.py`. It computes
the same full set of student posterior covariances using an LDLᵀ
factorization and symmetric inverse, grouped in blocks of eight.
A nonpositive pivot or a batch with max absolute entry of
`A @ inverse - I` above 1e-10 triggers the NumPy fallback.
This is a numerical alternative, so floating-point rounding and close
validation decisions can change. Unset `MTPL_RATING_COV_LIB` when
reproducing earlier results.

Prepare [Computer](DATASETS.md) and the four optional [native
libraries](SLOPES.md) from the repository root. Use one BLAS thread.
Use any one permitted logical core on Linux, or omit taskset elsewhere.
Build on the same CPU where the optional library will run.

~~~sh
unset MTPL_RATING_COV_LIB
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
rev=8466894821cee04623f15f5b794bfd19599e9a86
mkdir v13_reference
git archive "$rev" bench/ratings12.py | tar -x -C v13_reference
c++ -std=c++17 -O3 -march=native -ffp-contract=off -fPIC -shared bench/ratings14_cov.cpp -o cov.so
out=results/ratings14
taskset -c 6 python bench/ratings14_speed.py --reference v13_reference/bench --lib cov.so --out "$out"
python bench/ratings14_speed.py --audit --out "$out"
python bench/ratings13_speed.py --check
MTPL_RATING_COV_LIB="$PWD/cov.so" python bench/ratings13_speed.py --check
~~~

The timing run verifies the v13 file digest. Both versions use the same
dependencies. The common initializer uses the original NumPy inverse
unless the new caller explicitly supplies a replacement. The runner
enables it only for the LDLᵀ variant. After one discarded warm-up per
method and version, seeds 1450270–1450275 use all six execution orders.
Each version uses the same three-arm workflow, including calibration,
validation, selection, refit when applicable, scoring and prediction
export. Process CPU seconds exclude imports, loading and parity checks.
Speedups divide the v13 median by each variant's median. Strict wins
and individual timings help assess run-to-run noise.

Each triple checks identical v13 and default validation and test
records and byte equality of calibration coefficients and predictions.
The LDLᵀ comparison requires unchanged choices and step fractions,
absolute errors up to 1e-10 on predictions and calibration coefficients,
and errors up to `1e-10 * (1 + abs(reference))` on other numeric fields.
The offline audit checks the exported counts, timing logs, error bounds
and summary. Rerun the models to recheck numerical equality.
