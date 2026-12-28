# Computer ratings and NMSE coverage

This experiment asks whether information about each student's training
rating distribution can improve the two [v10 fits](TRANSFER.md). It keeps
the original solvers, graph, geometric median predictor and primary
metrics. The calibration proposal and the catalogue coverage analysis
are additional experiments beyond the papers.

## Reproduce

Use the [data cache](DATASETS.md) and [optional native builds](SLOPES.md).
From the repository root, append `--cache PATH` to data commands for a
local cache. The two audits need only the logs and Python dependencies.
Use a new directory for training.

~~~sh
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
out=results/ratings11
python bench/ratings11.py isolation
for method in MTPL MMTPL
do
  python bench/ratings11.py "$method" --out "$out"
  python bench/ratings11_oof.py "$method" --out "$out"
done
python bench/ratings11.py audit --out "$out"
python bench/ratings11_oof.py audit --out "$out"
~~~

The main runner also accepts `--base 1150270` for one batch. Run all
batches before auditing. The isolation check compares the first profile
of each method with its v10 implementation, then perturbs only test labels
and repeats all validation decisions and final fits on the first split.

## Proposal in the original coefficient spaces

1. Build the catalogue from the distinct designs present in training.
   For each student, find catalogue entries that student has yet to
   rate in the training fold. The routine expects equal positive counts
   of such entries. The catalogue includes designs seen for other
   students. Predictions for entirely new catalogue designs or students
   require a separate evaluation.
2. Predict each of those ratings with the existing weighted geometric
   median. In centered response units, let z be a prediction and let
   y and s be that student's training ratings and population standard
   deviation. Form a weighted average of y with normalized weights
   proportional to `exp(-(y - z)^2 / (0.5 * (s^2 + 0.2)))`.
   The candidate correction is 3/8 of this average minus 3/8 of z.
3. Estimate one task direction by regressing these corrections onto
   the corresponding catalogue designs with ridge 1/4, including the
   intercept. Cache the query graph and the small dual ridge operators
   for the current training fold. No held-out features, labels or values
   of the test variance are used to construct a direction.
4. Scale task factors by `min((s / 2.25)^0.25, 1.03)`. For MTPL, project
   the direction onto the first basis column using its task loading.
   For MMTPL, project it onto the task loading using the scaled feature
   factors. In both cases the conversion multiplier for coefficient a
   is `a / (a*a + 0.001)`.
5. Treat fitting and calibration as one proposal. Try fractions 1, 1/2,
   1/4 and 1/8 of the factor and loading corrections, accepting the first
   strict decrease of the exact target objective **relative to the raw
   start before the final fit**. Fall back to the uncalibrated fit if all
   four fail. The correction can increase training loss relative to the
   intermediate v10 fit. Assess predictive value with held-out errors.

All settings were frozen after training and validation experiments using
the 1110xxx series. Each arm selects its own earliest minimum of validation
RMSE over the 14 profiles of the corresponding v10 method.

| Arm | Fitted predictor |
|---|---|
| start | v10 MTPL low-rank start or MMTPL accepted residual proposal |
| calibrated_start | Apply the full correction directly to start, as an unrestricted diagnostic without final fitting or an objective check |
| v10 | Uncalibrated final fit |
| full | Joint fit with the safeguarded calibration |

For MTPL the first 20 seeds from 1150270 use 60/20/20 splits, then refit
on 80% with feature scaling fixed from the first 60%. For MMTPL the three
20-seed batches beginning at 1150270, 1160270 and 1170270 use 70/20/10
and no post-selection refit. The same students and observations recur
across splits. Strict win counts are descriptive.

## How to read the metrics

The primary NMSE averages a task's test MSE divided by its sample
variance over tasks with variance above 1e-15. Equal task sizes make
the sample-count weighting uniform here. The `undefined` field counts
omitted task/split pairs. Zero variance leaves this ratio undefined,
even for an exactly correct prediction. RMSE and MAE include every row.

The supplementary `pooled` ratio divides the sum of **all** task MSEs
by the sum of task sample variances within a split. A zero-variance
task contributes its actual MSE to the numerator. The logs include
`mse_omitted` so this contribution is visible. Pooling weights high-variance
tasks more strongly. It cannot be compared directly with the published
mean of ratios.

The [coverage diagnostic](ratings11_oof.py) uses two further repetitions,
1180270 and 1190270. Rotate a permutation for each student to hold out
four designs at a time for MTPL or two for MMTPL. Each fold performs
fresh feature scaling, graph building, validation selection and any
refit. The runner checks every rating is scored exactly once per
repetition. The `*_tasks.csv` files aggregate each student's errors
over those 20 out-of-fold predictions. `oof_summary.csv` averages
the resulting student metrics and counts paired student wins relative
to v10. The one student with constant ratings across the entire catalogue
still has undefined NMSE. The 20-rating normalization differs from the
main protocol, so keep these results separate from the paper comparison.
