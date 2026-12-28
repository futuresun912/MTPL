# Computer ratings with cross-fitted calibration

This optional experiment extends the [v11 calibration](ratings11.md)
for MTPL and MMTPL. It asks whether residuals from masked training rows
can improve squared error once each student's entire catalogue has been
scored out of fold. It leaves the two paper objectives, their distinct
factorizations, and the geometric median prediction rule unchanged.
The extra estimation step was developed after the papers.

## Reproduction

Use the [data cache](DATASETS.md), Python dependencies and optional
[native builds](SLOPES.md). Append `--cache PATH` to the first three
Python commands to use a nondefault cache. Start with a fresh destination.

~~~sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
out=results/ratings12
python bench/ratings12_audit.py --check
python bench/ratings12.py MTPL --out "$out"
python bench/ratings12.py MMTPL --out "$out"
python bench/ratings12_audit.py --out "$out"
~~~

For a single batch append `--base 1250270` or one of the three rotation
seeds below to the relevant training command. The offline audit checks
the complete set of validation profiles, objective bounds, selected
results, task counts and aggregate errors. It generates both summaries
on the first run and verifies them on later runs. The separate `--check`
uses the data to compare two controls with v11, changes held-out test
ratings, and checks that masking prevents each withheld training label
from entering its own predictor. Use `--mask-only` to run the last
check alone.

## Calibration fit

1. Preserve the existing training standardization and split each
   student's permuted training rows into four blocks. Omit each block
   in turn, recompute task means, rebuild graphs and fit the **second**
   (zero-based index 1) v10 profile of the corresponding method on the
   remaining rows. This fixed index is independent of outer validation.
2. Use only designs seen by the remaining students to construct a
   training catalogue. The check for exactly one matching design per
   withheld row requires the repeated-design structure of Computer.
   For each hidden row, compute the residual of the inner predictor and
   25 calibration covariates. These include predictive level, distance
   beyond the student's rating range, three kernel-weighted rating
   shifts, training noise, pooled and dominant attribute effects, and
   their interactions with rating spread. The covariates are computed
   before revealing that row's score. The pooled design transform uses
   features from the outer training fold and is fixed during masking.
3. Pool the masked residuals and covariates across students. Use ridge
   regression with a penalty of 80. For each student, scale predictors
   and targets by the inverse square root of one plus the standard
   deviation of their masked residuals. Divide each weighted predictor
   column by its standard deviation with a floor of 1e-6. The constant
   term has scale 1 and is also penalized. All four inner fits are
   reused across the 14 outer validation profiles.
4. For each profile, refit v10 and evaluate the learned residual
   direction at the unrated designs in the training catalogue. Project
   the direction into the first MTPL basis or the MMTPL task loading
   with the [v11 ridge operator](ratings11.py). Add half of this update
   to 3/4 of the v11 direction for MTPL or 7/8 for MMTPL. Apply the
   same backtracking safeguard as v11. Fitting plus calibration must
   decrease the objective relative to the pre-fit start. An intermediate
   uncalibrated fit may have lower training loss than the joint result.
   A rejected correction falls back to that uncalibrated fit.

Development used only training and validation rows in the 1210010–29
and 1210060–75 series. For each new split, `v10` (uncalibrated), `v11`
(previous calibration) and `full` (cross-fitted correction) use identical
v10 factors at each profile. Each arm selects the earliest minimum of
its own validation RMSE over the same 14 profiles. Their validation
budgets match. The extra four fixed training fits per calibration make
computation unequal. No validation or test responses enter the initial
calibration fit. For MTPL only, after selection the model and calibration
are both recomputed on the enlarged training set.

## Reading the results

- `summary.csv` covers 20 ordinary holdouts per method, starting at
  1250270. MTPL uses 60/20/20 with an 80% refit. MMTPL uses 70/20/10
  with no refit. `n` counts splits. Each win is a strictly smaller
  split-level error. The `pooled` error is the sum of all task MSEs
  divided by the sum of task sample variances.
- `oof_summary.csv` uses three independent permutations of the same
  ratings, seeded at 1260270, 1270270 and 1280270. Each repetition
  rotates the catalogue through five MTPL or ten MMTPL folds. Every
  rating receives exactly one out-of-fold prediction per repetition.
  Each outer fold runs fresh selection and calibration. Aggregate a
  student's errors over all 20 held-out ratings before calculating the
  final metrics. Wins count students. For the pooled ratio, compare
  student MSEs divided by the common mean of all student variances.
- `delta_v10` and `delta_v11` subtract the indicated reference from the
  reported method. Negative values favor the row. Task NMSE excludes
  sample variances at most 1e-15. All other metrics include every rating.
  The OOF denominator differs from the original split-level denominator.
  Compare OOF results only with other OOF results on the same rotation.
  Repeated splits share students and ratings, so wins are descriptive.
