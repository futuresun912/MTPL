# Computer calibration with optional control arms

[The four-fold calibration](ratings12.md) still fits 14 profiles and
reports all three arms by default. In both MTPL and MMTPL the last
posterior-mean update no longer constructs noise and weight statistics
that would only be read in a subsequent iteration. The correction step
reuses sample coefficients. Export and scoring now share the same test
predictions. When MTPL refits on the larger training set, only the
corrections selected for each winning profile are needed. MMTPL retains
its original training fit.

If only the cross-fitted model is needed, the following call skips scoring
the two control arms. It retains both ingredients of the full correction,
the complete validation grid and the usual objective checks. Use the
default mode for ablation studies. From the repository root:

~~~sh
PYTHONPATH=bench python -P - <<'PY'
from ratings12 import load, run
raw = load("Computer", ".cache")
for method in ("MTPL", "MMTPL"):
    predictions = {}
    tests, trace = run(raw, method, 1540270, predictions=predictions, full_only=True)
    print(method, tests[0]["rmse"], len(trace), predictions["full"].shape)
PY
~~~

The example uses Python 3.11+ with -P to prevent native libraries in
the current directory from shadowing Python modules. Run scripts directly
from the repository root for the comparison below. Prepare the
[Computer data](DATASETS.md) and build and export the four optional
[native libraries](SLOPES.md). Use the same BLAS, native libraries and
CPU for both versions. The optional [v14 posterior](ratings14.md) is
enabled for all timed paths here. Replace 8 with a permitted CPU or
omit taskset on platforms without processor affinity support.

~~~sh
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
c++ -std=c++17 -O3 -ffp-contract=off -fPIC -shared bench/ratings14_cov.cpp -o ratings14_cov.so
export MTPL_RATING_COV_LIB="$PWD/ratings14_cov.so"
rev=e4c716b9b599c12af6d2a2cacc1c228f9c6ad894
mkdir v14_reference
git archive "$rev" bench/rating_prior.py bench/ratings11.py bench/ratings12.py | tar -x -C v14_reference
out=results/ratings15
taskset -c 8 python bench/ratings15_speed.py --reference v14_reference/bench --out "$out"
python bench/ratings15_speed.py --audit --out "$out"
python bench/ratings15_speed.py --check
python bench/test_rating_prior.py
python bench/ratings13_speed.py --check
unset MTPL_RATING_COV_LIB
python bench/ratings12_audit.py --check
unset MTPL_WEBER_LIB MTPL_EDGE_LIB MTPL_FACTOR_LIB MTPL_PROX_LIB
python bench/ratings15_speed.py --check
~~~

The runner verifies the three v14 reference file digests. Each method
gets a discarded warm-up triple, then seeds 1540270 through 1540275
cover all six execution orders. Process CPU time includes the split,
calibration, validation, selection, any refit, scoring and prediction
export. It excludes imports, data loading and parity checks. Speedup is
the ratio of v14 to current median seconds. Wins count strict reductions.
Short timings are sensitive to background load.

For each seed, the v15 default must match the v14 three-arm test and
validation records exactly. The full-only run must match the subset of
those records belonging to the full arm. Calibration vectors and exported
predictions for the corresponding arms must match byte for byte. The
`predictions` field counts all three arms, and `selected` and `rmse`
refer to the full arm. Compare the three-arm rows for a matched workload.
Full-only rows also save the work of producing controls. The offline audit
checks timing and parity flags and recomputes the summary. Rechecking
individual scores and predictions requires rerunning the models.
The independent `--check` uses a synthetic catalogue. It shifts test
ratings by 100 and verifies that skipping controls preserves all full
validation records, learned calibration coefficients and test predictions
while the reported test error responds to the shift.
