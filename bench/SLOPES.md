# Local slope initialization and Optuna for MMTPL

This companion to the [two-level experiment](JOINT.md) tests whether the
fitted model improves on its starting predictor, how much the two levels
contribute and what adaptive tuning adds at the same trial count. The
squared loss, three penalties, graph and Weber prediction rule are unchanged.
The local starting vectors can now vary along the input features as well
as the intercept. The two initializers use training rows only.

## Reproduce

Use Python 3.10+, NumPy, SciPy, scikit-learn and Optuna. The reference TPE
traces use Optuna 5.1.0. Replaying the sampler can require the same version.
Use a new output directory. From the repository root on Linux, build the
optional CPU libraries for the accelerated run. Without these exports the
solver runs in Python, with the existing NumPy stopping rule for Weber.
For an existing [data cache](DATASETS.md), append `--cache PATH` to the
commands that load the real datasets.

~~~sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
for lib in weber edge_ops proximal fast_factor
do
  c++ -std=c++17 -O3 -ffp-contract=off -fPIC -shared "bench/$lib.cpp" -o "$lib.so"
done
export MTPL_WEBER_LIB="$PWD/weber.so" MTPL_EDGE_LIB="$PWD/edge_ops.so"
export MTPL_PROX_LIB="$PWD/proximal.so" MTPL_FACTOR_LIB="$PWD/fast_factor.so"
python bench/test_slopes.py
out=results/slopes
for data in Computer Parkinsons
do
  python bench/joint_levels.py "$data" --seeds 840270 850270 860270 870270 --repeats 20 --out "$out/v7"
  python bench/slope_search.py "$data" --out "$out"
  python bench/slope_search.py "$data" --step-study --out "$out"
done
python bench/slope_search.py Computer --distinct --out "$out"
python bench/audit_slopes.py "$out"
~~~

The audit uses only the logs. For a quick development run in a separate
folder, use `--validation-only --seeds 740010 --repeats 1`. Development
used validation subsets of the 740010, 750010, 760010, 770010, 780010,
790010, 800010 and 805010 series. The first two evaluation batches
(840270 and 850270, 20 consecutive seeds each) compare the fixed and TPE
searches. On two more batches (860270 and 870270, 20 seeds each), repeat
both searches and test an additional local step length. All batches reuse
the same underlying observations. The split is 70% training, 20% validation
and 10% test within task, with rounding. Computer uses the original rating
attributes. Parkinsons uses the [voice preprocessing](voice_prior.py).
These splits evaluate new rows within task, not new students or patients.

## How the local vectors are constructed

- **Computer.** Average residuals from the [student prior](rating_prior.py)
  over training rows sharing a design. Project these means off the pooled
  linear design. At each design fit a ridge slope with penalty 0.1 on the
  eight nearest other distinct designs and any ties at the boundary.
  Each neighbor receives equal weight, normalized to sum to one.
  The earlier projection uses all training designs, including the anchor.
  No query feature, label or neighborhood is used to estimate the field.
- **Parkinsons.** Reuse the per-subject Cholesky factor of the Gaussian
  kernel plus 0.25 times the identity. Differentiate the fitted residual
  smoother at training rows. Subtract the induced change in linear
  prediction from the local bias. This preserves the initial prediction at
  each training row while changing the coefficients given to the predictor.

For a desired local correction v and a task factor a, the initial loading
change is proportional to `v*a/(a*a+epsilon)` elementwise. This regularized
inverse limits the effect of small factors. Epsilon is 0.001 on Computer
and 0.005 on Parkinsons. On Computer the intercept factor is divided by 32
and its loadings multiplied by 32 before scalar balancing. For every
fitted arm apply the restriction and then [balance](balance_check.py) the
factors. Full and local models enter with the same sample coefficients.
The global-only model discards the local vectors. All fits use p = 1, at
most three outer steps and two inner updates, with a monotone objective
check. See [profiles](slope_search.py) for the exact numerical grid.

## Controls and budgets

| Label | Selection |
|---|---|
| start | Independently selected starting predictor before optimization |
| offset_only | Full fit with the fixed grid and local slopes disabled at initialization |
| fixed | Fourteen specified candidates for each of full, global and local |
| tpe | Same first eight fits, then six Optuna proposals per fitted arm |
| quarter | Fixed grid with the local update fraction divided by four, on the second 40 splits only |
| distinct_global | Additional Computer control with 14 distinct task-only configurations |
| v7 | Earlier full, global and local fits on the same splits |

Each search keeps the earliest validation RMSE minimum per arm. TPE holds
the entire starting sequence fixed. Each arm has its own history and a
sampler seeded by the split. It searches the three positive penalties on
a log scale from one quarter to four times (0.125, 16, 0.03125) on Computer
or (128, 8, 1) on Parkinsons, in implementation order. Identical prefix
fits are shared. The histories are kept separate. The test set enters
only after selections are complete. Validation rows are never used to refit.

The number of trial positions is the same, but some become redundant after
a restriction. On Computer, fixed global has seven unique settings because
a global model ignores local starts and damping. The first eight TPE trials
include one such duplicate. The offset-only control has eleven unique
settings. The separate global sensitivity check keeps each distinct global
setting and replaces repeats by a logarithmic fusion path. It still makes
14 evaluations, with no test-based choice across searches. Parkinsons
already has 14 distinct matched global settings. The quarter-step control
reuses the fixed global fit since it has no active local updates.

## Read the summaries

The audit checks every candidate, replays 480 Optuna histories from
validation scores, verifies the winners and writes `summary.csv`. Rows
are available per batch, for the first 40, for the additional 40 and for
all 80 splits per dataset where applicable. Differences are full minus
control. Standard deviations use the sample convention. Win counts use a
strict reduction. The full models are compared with both independent
single-level fits on each split.

- `beats_both` uses the matched global and local controls.
- `beats_distinct` substitutes the additional Computer global grid.
- `also_beats_start` and `distinct_and_start` further require a win over
  the independently selected start under the corresponding comparison.
- `late_winners` counts full-model selections from the last six candidates.
- `excluded` counts task/split pairs with undefined NMSE. Computer has two
  test observations per task. Its partial NMSE is diagnostic.

Only fixed versus offset-only isolates the local slope initialization.
Only quarter versus fixed isolates the local update fraction. Repeated
holdouts can overlap. Win rates are descriptive and do not establish
statistical significance.
