# Shared residuals and matched local controls

These experimental warm starts use the two existing solvers. MTPL learns a
low-rank basis and loadings. MMTPL uses feature-wise factors and can give
both task nodes and training examples nonzero coefficients. The loss and
Weber prediction rule of each solver are unchanged. The new directions,
early stopping and the supervised acoustic variant are implementation
choices. They are not algorithms reported in the papers.

## Reproduce

Use [the Python environment and optional native builds](SLOPES.md).
Optuna is needed for the tuning comparison and its tests. Use fresh
directories, one BLAS thread and the same native libraries throughout.
Append `--cache PATH` to data commands for a [local cache](DATASETS.md).

~~~sh
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python bench/test_transfer.py
python bench/mt_ratings.py --out results/mt
python bench/mt_ratings.py --audit results/mt
python bench/mt_ratings.py --isolation
for name in Computer Parkinsons
do
  python bench/transfer.py "$name" residual --out results/joint
  python bench/tune_transfer.py "$name" --out results/tpe
done
python bench/transfer.py Parkinsons metric --out results/joint
python bench/replay_transfer.py results/joint
python bench/audit_transfer.py results/joint
python bench/tune_transfer.py audit --out results/tpe
~~~

A short validation-only MMTPL run can use a separate folder and
`--validation-only --seeds 1010340 --repeats 1`. For a single fitted
model with no ablations, use the following from Python with `bench`
on the import path. The inputs here are lists of per-task blocks from
the Computer pipeline as returned by `repeated.partition`. Use the
provider's feature transformation for other datasets.

~~~python
from controlled import provider
from tune_transfer import select

study, val = provider("Computer").prepare(train_x, train_y, validation_x)
chosen, trace = select(study, val, validation_y, seed=42, modes=("grid",))
profile, theta = chosen["grid"]
~~~

Use `modes=("tpe",)` for automatic tuning. `theta` is a matrix of
training-row coefficients for centered responses. Use the study's
`score` with `fast_models.queries` to restore task means at evaluation.
`transfer_step.fit_full(study, profile, cache)` fits a single configuration
from `residual_step.grid`. Use a fresh dictionary for each training fold.

## Computer

The training catalogue consists of distinct feature rows in the training
set. Each student's training residuals are divided by a partially pooled
response scale. Subtract the mean for each design and put the resulting
contrasts in a student-by-design table. Missing contrasts are zero. A
ridge fit for each design uses the students who rated it to predict its
contrast from all standardized columns (ridge 300). Setting the fitted
diagonal to zero removes direct self-copying. This uses the full training
set and is not a leave-one-out estimate. Restore design means and scales
to obtain a field of corrections.

- **MTPL** uses the [controlled](CONTROLLED.md) starts as baselines.
  Fit a task correction to catalogue rows present in training but unrated
  by that student. Retain four singular directions from the nonlinear
  local slopes alongside one task direction. Compare the new start
  (`svd_start`) to its fit (`svd`) and the earlier `raw` and `controlled`
  models. Rank, gain and fusion change together. Each arm selects on
  60/20/20 splits and refits on 80% before testing. The initial feature
  scaling is estimated on the 60% training partition. See
  [mt_ratings.py](mt_ratings.py) for the settings.
- **MMTPL** uses the [v9 pilot and target penalties](RESIDUAL.md).
  Project the field onto the catalogue design matrix. Assign its linear
  projection to task nodes and fit the remainder with the v9 local
  ridge operators. Convert both to loadings by multiplying by
  `a / (a*a + .001)`. Multiply the proposal by
  `1.5 * residual / .875`, backtrack for a strict target decrease,
  refine for up to two outer iterations and try a task intercept shift.
  A local-only model receives the initial task predictor in its local rows.

## Parkinsons

Start from the v9 accepted residual proposal. Let P be the row-normalized
symmetric local adjacency on training examples and theta the training
parameter matrix. Regress the row-wise discrepancies
`x[i] @ (theta[i] - (P @ theta)[i])` on each subject's own design, using
mean squared error plus a unit ridge penalty. This neighbor average only
constructs a training direction. Test prediction still uses the geometric
median. Double the resulting slope and map it to the refined loading
coordinates with `u / (u*u + .005)`. Add one quarter of the task intercept
correction. The full and folded-local arms both get this information.

The two alternating updates and the compensation form **one joint step**.
Try compensation fractions 1, 1/2, 1/4, 1/8 against the objective *before*
these two updates. If all fail, keep the uncorrected alternating fit.
Compensation can increase loss relative to the intermediate fit. The
audit checks initial, proposed and final target losses. The v9 centered
fit remains a separate comparison. Its global-only predictor has no
local variation to compensate. The `metric` run uses the separate
[training-label acoustic transform](voice9.py), which changes input
coordinates and distances.

## Paired MMTPL controls

| Label | Meaning |
|---|---|
| v9, v9_local, v9_global | Earlier joint, local with task intercept, and global fits |
| proposal | Accepted update before joint refinement |
| full | Joint update with task and local rows |
| global | Task rows alone, using the linear correction on Computer |
| local | Local rows with a uniform task intercept correction |
| local_fold | Local rows with both the task and local directions available |

The folded model can represent a task contribution by broadcasting it
to its local rows. Its sparsity cost and accepted step can differ. On
Parkinsons, global and local coincide with their v9 counterparts.
The strict `both` count uses global and local_fold. Compare to local
separately. A gain over the old local control alone does not isolate
the benefit of storing task coefficients separately.

Use 14 profiles per arm on each of 80 splits at 70/20/10. The four
batches start at 1040270, 1050270, 1060270 and 1070270, with 20 seeds
each. Select the first validation RMSE minimum without refitting. The
`independent` rows use each arm's own choice. The `at_full` rows use
the joint model's choice, recording each arm's actual validation error.
There is no test scoring inside selection. The `centered` field is the
accepted intercept fraction or, on Parkinsons full and local_fold, the
fraction for the combined compensation. RMS columns measure the norms
of the two effective parameter contributions before summation.

The optional [tuning study](tune_transfer.py) uses 20 different splits,
1090270–1090289, with original coordinates. Grid and TPE share the
first eight profiles. The remaining six trials either follow the grid or
use TPE to choose one of eight templates, a continuous residual gain and
a pilot fusion multiplier in [0.25, 4]. Both policies are reported.
Development used validation data from the 1001xxx through 1005xxx
series, plus 1010340 for a smoke test.

These are repeated, overlapping within-task splits. Wins are descriptive.
Zero test variance can occur on both datasets. NMSE omits those tasks
and records the count in `undefined`. RMSE and MAE include all tasks.
The optional replay refits all 240 joint winners from the raw splits,
checks every metric, and writes `replay.csv` with excluded row counts
and the largest weighted NMSE contribution. The offline audit validates
this file if present. Run replay once in a fresh experiment folder.
The two papers use different splits. See the [citations](../CITATIONS.bib).
