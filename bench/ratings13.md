# Reducing the cost of Computer calibration

The [Computer experiment](ratings12.md) and the [grid and Optuna
runner](tune12.md) now use the same optimized path. The outer validation
grid, four inner fits, posterior updates, graph penalties, calibration
features and refit policy are unchanged under the default settings.
`ratings12.learn(f, folds=2)` is a separate, smaller calibration budget
that changes the inner training splits. All parity timings here keep
the default `folds=4`. These changes apply to Computer ratings only.

- Build the training graph required by the requested solver once.
  MTPL still initializes from the same task slopes. Its common start
  uses just the task and feature arrays, without constructing an unused
  complete MMTPL task graph.
- Compute the inverse map from rows to unique designs once per outer
  training fold. Share it between the posterior and residual steps.
  Every inner fit must still contain all the designs. Subset the map to
  the unmasked rows, recount the occurrences and rebuild the graph,
  task means, posterior and residuals on these rows alone. Never reuse
  training statistics across the MTPL validation and refit stages.
- In native mode, each geometric median stops independently. Predict and
  compute calibration features only at the masked designs of each inner
  fit. The pure NumPy predictor uses a stopping test across all queries,
  so it retains the full unrated catalogue. The test labels are used only
  for scoring after validation and any MTPL refit.

## Paired comparison

Run from the repository root with the [Computer data](DATASETS.md) and
the same optional [native libraries](SLOPES.md) for both versions.
Set the library paths before starting Python. Prepare an empty output
directory. On Linux, replace CPU 2 with one permitted logical processor.
Omit the affinity prefix on platforms without taskset.

~~~sh
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
rev=50c79384fae4657b2ee715c8511afbcf0abdfd7a
mkdir v12_reference
git archive "$rev" bench/ratings12.py | tar -x -C v12_reference
out=results/ratings13
taskset -c 2 python bench/ratings13_speed.py --reference v12_reference/bench --cache .cache --out "$out"
python bench/ratings13_speed.py --audit --out "$out"
python bench/ratings13_speed.py --check --cache .cache
python bench/ratings12_audit.py --check --cache .cache
~~~

The benchmark verifies the reference file digest and uses the same
dependencies in one process. It discards one warm pair per method
and alternates order for six seeds from 1390270. Each pair checks
all 42 validation records (14 profiles for each of three arms) and
the three selected records for equality. It also checks the calibration
coefficients and every exported test prediction byte for byte. MTPL
learns a second calibration when refitting on the training and validation
union. MMTPL retains the training fit.

In `speed_pairs.csv`, times are process CPU nanoseconds. The `selected`
column refers to the full arm. `predictions` counts all three arms.
In `speed_summary.csv`, speedup is the ratio of old and current median
seconds. Wins count strict reductions in individual paired CPU times.

- `workflow` includes splitting, all training and calibration, validation,
  selection, refits, test scoring and test prediction export. It excludes
  imports and dataset loading.
- `learn` is the time spent in the calibration calls inside this workflow.
  Shared outer design indexing now takes place at fold preparation and
  is charged to the workflow. The calibration and workflow timings
  overlap. Do not add them or compare these three-arm timings directly
  with the v12 joint-only benchmark.

The offline audit verifies record coverage, timing consistency, parity
flags and both summaries. Checking predictions again requires the
original dataset and the reference run. CPU scheduling and background
load can affect the timing results.

The separate `--check` in `ratings13_speed.py` tests cache parity and
label isolation for the first masked block of each budget and method.
It also rejects unsupported budgets. Unset the native library variables
to check the pure NumPy code path.

## Optional two-fold budget

The two-fold study halves the number of inner fits. Each student still
contributes every training rating exactly once to the masked residual
table. Inner predictors now see only half of their training rows, so
accuracy can change. Keep all 14 validation choices, the same ridge
penalty and the MTPL refit. Use the repository root and a fresh folder.

~~~sh
out=results/ratings13
taskset -c 3 python bench/budget13.py --method MTPL --out "$out"
taskset -c 5 python bench/budget13.py --method MMTPL --out "$out"
python bench/budget13.py --audit --out "$out"
~~~

Adjust or omit CPU affinity as needed. Each method discards a warm pair,
then alternates order on 20 seeds starting at 1400270. This experiment
times the joint-only grid under both budgets, excluding dataset I/O.
The log uses mean error and median CPU seconds. Deltas are two minus
four. Wins count strictly smaller values. Undefined task NMSE excludes
the same zero-variance tasks under both budgets. See [tune12.md](tune12.md)
for grid and Optuna options.
