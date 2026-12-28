# Parkinsons MMTPL with a training-only residual metric

This optional extension evaluates how much changing a task row helps
once the local control can use the same training information. It also
tests whether the task rows lower the penalty **at identical predictions**.
The two questions have separate outputs.

## Reproduction

Use the [data cache](DATASETS.md), Python dependencies and optional
[native builds](SLOPES.md). From the repository root, run the following
in a fresh output directory. Supply `--cache PATH` to training and replay
if the data are stored outside `.cache`.

~~~sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
out=results/voice11
python bench/test_voice11.py
python bench/voice11.py residual --out "$out"
python bench/voice11.py metric --out "$out"
python bench/audit_voice11.py "$out"
python bench/audit_voice11.py "$out" --replay
~~~

One invocation trains three batches of 20, starting at 1180270, 1190270
and 1200270. Batches can also run separately with `--bases SEED`.
The offline audit checks the complete design, validates recorded
objective bounds and rebuilds the two summaries. Replay refits the
120 selected joint models and checks the logged diagnostics and errors.
Replay also writes `tasks.csv`. Its contribution column is each subject's
test MSE divided by sample variance and weighted by its share of the
test rows with defined ratios. A blank denotes an undefined ratio.
When present, this file is checked against the logged test RMSE, NMSE
and coverage by the offline audit. No split or subject is removed on
the basis of a large positive contribution.
Use the same numerical environment for training and replay. To deploy
a selected profile, `models(study, p, {}, version, full_only=True)`
returns its coefficients and log under the key `full`. Reuse a cache
only for the same training fold and feature pipeline.

Each subject contributes training, validation and test rows (70/20/10,
4111/1174/590 overall). All six arms use the same 14
[profiles](residual_step.py) and choose the first minimum of validation
RMSE independently. There is no refit on validation, extra tuning or
Optuna search in this comparison. The `at_full` diagnostic applies the
joint winner's index to all arms. All test outcomes are computed after
selection. `--validation-only` omits test scoring during development.
Design exploration used separate 113xxxx seeds. Observations recur
across splits and can also occur in earlier development splits.

## Two fixed pipelines and a common proposal

* `residual` keeps the v10 rank and partial whitening coordinates.
* `metric` keeps the additional [v9 transformation](voice9.py) learned
  from training scores, including its use in graph construction.
* Both new fits learn another supervised metric **only inside the
  training update**. Short ties (2 to 6 equal training scores within a
  subject) provide a scatter estimate. They need not denote a common
  recording session. The new map L uses ridge 0.05 and spectral power
  3 for residual, 1 for metric. The query rule remains unchanged.

Fit the [v10 pilot](TRANSFER.md). For each training subject, smooth its
pilot residuals with kernel exp(−||Lᵀ(x−x′)||²/16) and ridge 0.5.
Differentiate in the original coordinates with metric LLᵀ. The gain
averages the profile residual gain and a clipped regression slope on
the smoother's deleted predictions. This deletion holds the pilot
and metric fixed. It is an internal weighting rule, not an independent
out-of-fold test. Mix the resulting local direction equally with the
accepted v10 residual increment. Backtrack against the target objective
at the pilot. The target regularization weights equal the pilot weights
divided by 256.

## Controls and cost decomposition

`v10`, `v10_local` (v10 local_fold) and `global` use the earlier fits.
`proposal` is the mixed update before refinement. Both `local` and
`full` start with that same predictor. The local control folds the task
rows into the individual rows and freezes task rows at zero. It still
uses a shared pilot, training information and task factors. This tests
the role of free task loadings during refinement.

The joint start also tries a common task vector c. For fixed effective
loadings w, minimizing T||c||₁ + Σᵢ||wᵢ−c||₁ uses the coordinatewise
median of all w and T zeros. The transformation preserves the training
coefficients and within-task differences, and eliminates task-edge
distances. Keep this start only if the exact objective does not increase.

Both arms take up to two alternating steps, then propose the v10
interpolation correction, shrink the task mean by 1/16 and adjust the
within-task deviations. Their multiplier increases by 3/4 of the
residual regression slope clipped to ±3/8. Try fractions 1, 1/2, 1/4 and
1/8 with the pre-alternation objective as bound. A rejected correction
leaves the alternating result unchanged. The final objective can exceed
that intermediate value.

In `summary.csv`, delta is joint error minus control and both counts
strict wins against local and global simultaneously. In `costs.csv`,
fold the final joint solution into its local rows at fixed factors.
The runner verifies that all prediction coefficients stay identical.
The relative reductions in loading L1 and total objective are measured
against this folded representation. The weighted task-edge cost equals
the L1 saving times its target weight minus the objective saving.
These representation savings do not establish a gain in prediction.
Repeated within-subject splits assess interpolation, not future visits
or unseen subjects.
