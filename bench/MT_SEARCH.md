# MTPL on many short regression tasks

[mt_search.py](mt_search.py) compares alternative **training-only starting
coefficients** under the MTPL objective and the original Weber prediction
rule. It uses the batched Python solver with K = 3. The MATLAB API and the
earlier [tuning workflow](TUNING.md) are unchanged.

## Reproduction

Use Python 3.10 or later with NumPy, SciPy and Optuna. See the [data
conventions](DATASETS.md) and [optional prediction kernel](REFINEMENT.md).
From the repository root, run the commands below in a fresh output folder.
Existing baseline files from the same protocol can be reused.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python bench/test_mt_search.py
for name in School Sales Parkinsons Computer
do
  for seed in 60270 70270 100270
  do
    python bench/tune.py MTPL "$name" --seed "$seed" --extra 6 --out results/mt_search/baseline
  done
  python bench/mt_search.py "$name"
done
python bench/mt_compare.py results/mt_search
```

Use `--validation-only` on the search command for development. It writes
only a trial CSV and skips refitting and test scoring. Development of
starting ranges used validation rows on seeds 110010 to 110014. All splits
come from the same public datasets.

## Design

The random splits are 60% training, 20% validation and 20% testing.
The eight fixed proposals each have one warm-up step and two main
iterations. Six more Optuna TPE proposals vary the initialization,
three regularizers, step fraction, number of warm-up steps and main
iteration cap. The baseline has the same number of fixed and adaptive
proposals with a different initial grid, rank and iteration schedule.
The earliest lowest validation RMSE determines one refit on 80%.
The trial count matches across methods. Computational cost can differ.

| Dataset | Starting coefficients and preprocessing |
|---|---|
| Sales | Fit a shared slope with ridge-regularized product deviations and free intercepts. Calibrate the mean of five training lags to training response units. Move each intercept by 0, 1, 1.5 or 2 times the difference between this proxy and its training response mean. The last two values extrapolate under random splits. |
| School | Fit a partially pooled linear model with separate shrinkage of intercepts and slopes. Optionally double the scale of the three indicator columns 8–10 (one-based) for this fit only, then recover coefficients in the original feature coordinates. |
| Parkinsons | Map each subject's voice features to Gaussian mid-ranks. Interpolate using the fitted training quantiles with endpoints held constant. Apply this map to graph construction and regression. Initialize with per-subject ridge slopes and an optional quarter-median residual intercept adjustment. This changes preprocessing. |
| Computer | Compare ordinary empirical Bayes with partially standardized ratings. Shrink each student's response variance toward the pooled average. Restore the units of the coefficients before MTPL fitting. |

The mixed-effects start eliminates each task's regression block before
solving for the shared vector. A ridge of 0.001 on that vector stabilizes
collinear designs. The initial local residual fraction is 0.01. The full
MTPL solver then alternates updates to both factor blocks.

## Reading the results

The trial files record validation errors. The separate test files include
`pre_rmse`, the same refitted initialization and prediction rule before
any MTPL updates. Check this control whenever attributing a gain to the
optimizer. [mt_compare.py](mt_compare.py) verifies objective descent,
trial coverage, selection and matching sample counts. It writes
`paired.csv` with mean errors, sample standard deviations, signed
differences (new minus baseline), strict win counts and exclusions.
Repeated splits share observations.

The Sales data contain overlapping windows and precomputed normalization.
Training features may contain values from weeks also appearing as test
targets. The correction uses marginal training moments and does not
attempt to infer a temporal order. Results describe random holdouts only.
For future forecasting, start from unnormalized series with chronological
splits. Computer and Sales can have constant targets in a held-out task.
Those tasks contribute to RMSE and MAE and are excluded from NMSE.

## Parkinsons feature sensitivity

The optional `--ratios` flag works for both MTPL and MMTPL. On the raw
16-column voice input in [the loader](datasets.py), replace Jitter:DDP
with Jitter(%)/Jitter(Abs) and Shimmer:DDA with Shimmer:APQ3/Shimmer:APQ11.
Denominators are floored at 1e-12. This row-wise transformation requires
no labels. The subsequent scaling and rank transforms still use only the
current fitting partition. Report these results separately from the
original voice features.

~~~sh
python bench/mt_search.py Parkinsons --ratios
for seed in 60270 70270 100270
do
  python bench/paired_levels.py Parkinsons --ratios --seed "$seed"
done
~~~

MTPL writes under results/mt_search/ratios. To audit, put the same
three MTPL Parkinsons baseline studies and trial logs under its baseline
subdirectory, then run
`python bench/mt_compare.py results/mt_search/ratios --datasets Parkinsons`.
The MMTPL output uses the ratios suffix described in [the paired guide](PAIRED.md).
