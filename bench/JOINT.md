# When do both levels improve prediction?

This is a paired study of the decomposition behind Fig. 5 in
[Wang, Fei and Sun (2025)](https://doi.org/10.1016/j.patcog.2024.111213).
It compares MMTPL with the task term alone, the sample term alone and an
independently selected warm start. It retains the original squared error,
three penalties, graph construction and Weber prediction. The optimization
budget is short, so selection can be sensitive to the initial factors.
The earlier [matched study](CONTROLLED.md) remains available.

## Reproduction

Run from the repository root with Python 3.10+, NumPy, SciPy, Optuna and
scikit-learn. Use a fresh output directory. See [data sources](DATASETS.md)
for the cache and [native prediction](weber.md) and [factor updates](fast_factor.md)
for optional Linux C++ builds. The accelerated experiment uses all four
libraries. The NumPy fallback has a slightly different Weber stopping rule.
The fixed grid itself makes no Optuna proposals.

~~~sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python bench/test_joint_levels.py
out=results/joint
for data in Computer Parkinsons WQ
do
  python bench/joint_levels.py "$data" --out "$out"
done
python bench/joint_levels.py Computer --rating-map --out "$out"
python bench/audit_joint.py "$out"
~~~

For a quick development run use a separate directory and append
`--validation-only --seeds 530010 --repeats 1`. Each full run partitions
within task, using 70% training, 20% validation and 10% testing, rounded
per task. WQ has common row assignments across outputs. Fitting always
uses training rows alone. Selection completes before preparing test
queries. No refit on validation is performed.

| Dataset | Earlier ten-split batches | Additional batches | Validation criterion |
|---|---|---|---|
| Computer, both representations | 60270, 70270, 100270, 150270, 260270, 270270 | 620270, 630270 | RMSE |
| Parkinsons | Same six | 620270, 630270 | RMSE |
| WQ | First four | 620270, 630270 | RMSE + 0.7 MAE + 0.25 s NMSE |

Each number is the first seed of ten consecutive permutations. On WQ,
s is the median training target standard deviation across tasks. The two
Computer representations share the same target rows. The standard one
uses 13 attributes and an intercept. The optional supervised
[design correction](CONTROLLED.md) uses training errors for repeated
configurations, changing the graph. Report it separately. The voice
study uses the 16-column log contrasts and training transformations from
the matched study. WQ retains the [square-root representation](ROBUST.md).

## What changes in the solver

Use the same 14 candidate profiles in the same order in every arm. Each
fit takes up to three outer iterations with two inner updates and p = 1.
The first minimum validation loss in each arm wins. Start profiles were
developed on separate validation permutations in the 510010, 520010,
530010 and 540010 series. Full details are in [grid](joint_levels.py).

- **Computer.** For initial residual fractions 0.01 and 0.025, divide the
  intercept column of the factor by 16 and multiply its loadings by 16.
  Then minimize over one common scale. This changes the relative step sizes
  at fixed predictions. The shortest residual profile also applies local
  damping. The remaining six candidates keep the earlier settings.
- **Parkinsons.** The eight profiles with ridge strength at most 96 use
  column scaling at penalties (128, 8, 1) in implementation order and a
  step fraction of 0.5. The other six keep the earlier settings.
- **WQ.** Seven ridge and robust-slope combinations cross two residual
  clipping levels. All use column scaling. The starting kernel is only
  evaluated on training rows. The released grid and the earlier adaptive
  workflow have different priors and search strategies.

**Exact column scaling.** At these starts every nonzero difference of
neighboring loadings is confined to the intercept column, including after
each restriction. Multiplying factor column j by a positive c and dividing
its loading column by c preserves every sample predictor. The column's
penalty is then `u c + v/c`, with u the original weighted factor norm and
v the weighted loading L1 plus the entire fusion penalty for the intercept
column only. Its minimizing scale is `sqrt(v/u)` when both terms are
positive. Otherwise the scale stays at one. This formula is specific to
these starts. For general fitted pairs see the [post-fit bound](factor_scale.md).

**Local damping.** In [fit](fast_models.py), `local_fraction` defaults to
1. After the coefficient block proposes V from B, replace only its sample
rows by `B_local + local_fraction * (V_local - B_local)`. Then update the
factors and check the original objective. The Computer 0.01 profile uses
1/16. Controls with this option disabled are fitted and selected separately
for both full and local. The global-only constraint makes damping immaterial.

## Interpreting the controls

| Label | Question |
|---|---|
| full, local, global | Which model wins when each chooses its own settings? |
| start, linear | How strong are the independently selected initial predictors with and without local offsets? |
| local_at_full, global_at_full, start_at_full | What happens at the profile chosen by full? |
| full_at_local, full_at_global, full_at_start | What happens when full borrows the index chosen by another arm? |
| frozen_global, frozen_local | What happens when only one term of the fitted full model is kept, without any retraining? |
| undamped, undamped_local | What does disabling local damping do on Computer? |

The full and local arms start at identical sample coefficients. The local
arm absorbs the task loadings into its sample rows, then freezes its task
rows at zero. The global arm freezes sample rows at zero. For the frozen
diagnostics, prediction uses the original task response means in both cases.
The Weber rule operates on each retained coefficient field separately.
These predictions need not sum to the full prediction. A performance drop
after removing a term does not imply a separately fitted restricted model
would lose. The two factors need not have unique representations.

`paired.csv` reports mean errors, sample standard deviations, paired
differences (arm minus control), strict wins, ties and NMSE exclusions.
`simultaneous.csv` counts splits where full beats **both** independently
selected restrictions on the same metric and how often it also beats the
independent start. Do not add marginal wins. Each raw test log also records
the root mean square norm of the fitted local coefficient vectors in
`local_rms`. Frozen rows inherit the fit metadata of the full model.

RMSE is the task-size weighted mean of task RMSEs. MAE averages absolute
errors across rows. NMSE divides task MSE by sample variance on nonconstant
test tasks. Computer has only two test ratings per student and many zero
variances. Treat its partial NMSE as diagnostic. All splits reuse the same
underlying observations. Neither win counts nor differences between means
establish statistical significance. Original paper permutations are unavailable.

## Rebuild the older workflows and the pooled search

Keep the new logs in place. To reproduce the reference runs enable the
earlier [Weber kernel](weber.md) and edge and coefficient kernels, leaving
`MTPL_FACTOR_LIB` unset. Use the same package versions when replaying
Optuna on WQ. Previously computed matched logs may be reused.

~~~sh
out=results/joint
prev="$out/previous"
for data in Computer Parkinsons
do
  python bench/controlled.py MMTPL "$data" --out "$prev" \
    --seeds 60270 70270 100270 150270 260270 270270 620270 630270
done
python bench/controlled.py MMTPL Computer --rating-map --out "$prev" \
  --seeds 60270 70270 100270 150270 260270 270270 620270 630270
for seed in 60270 70270 100270 150270 620270 630270
do
  python bench/water.py --seed "$seed" --out "$prev/water"
done
python bench/audit_joint.py "$out" --previous
~~~

The second audit verifies each old and new selection and writes
`paired_previous.csv` and `simultaneous_previous.csv`. The `old_` controls
use the matched Computer and Parkinsons runs and the earlier WQ robust
study. The `union_` sensitivity check compares each arm's old and new
validation winners using the same loss, retaining the old one on a tie.
It uses two searches of 14 trials per arm with possible duplicate profiles.
It never takes a minimum over test errors. Compare the pooled arms with one
another. Their selection budget exceeds that of the main study.
