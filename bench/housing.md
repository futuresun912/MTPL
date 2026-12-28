# Housing under the journal protocol

This study compares MTPL and MMTPL on the 985 Sacramento transactions.
Housing appears in the [2025 journal paper](https://doi.org/10.1016/j.patcog.2024.111213).
Both rows use its 70/20/10 protocol. As in [the existing experiments](DATASETS.md),
the five sale-date tasks and per-task training min–max price transformation
are inferred. The paper values serve as approximate references. These splits
are for interpolation within dates and do not simulate forecasting later sales.

## Reproduction

Use Python 3.10+, NumPy, SciPy, scikit-learn and Optuna. For a matching CPU run,
enable the [edge, coefficient and factor libraries](fast_factor.md) and the
[Weber library](weber.md). Run from the repository root. All data readers accept
`--cache PATH`. Use a new output directory for training.

~~~sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python bench/housing_check.py
out=results/housing
for method in MTPL MMTPL
do
  python bench/tune.py "$method" Housing --pr --seed 830270 --repeats 30 \
    --extra 6 --out "$out/prior"
done
python bench/housing.py --out "$out"
python bench/audit_tuning.py "$out/prior" --repeats 30
python bench/housing_check.py --audit "$out"
~~~

The last two commands operate on CSVs without data or native libraries.
For a development run on a separate validation split use
`python bench/housing.py --validation-only --seed 825010 --repeats 1 --out results/pilot`.
Development used validation partitions in the 825010–825084 range.
The final runs cover seeds 830270–830299. Each uses 691 training, 195
validation and 99 test rows. All price and input scales are learned on
training rows. There is no refit on validation.

## What changes

All four designs retain the respective model objectives, five-neighbor
graph construction and Weber prediction. The last two change the graph's
input coordinates. Report their results separately.

| Design | Numeric columns excluding intercept | Training and prediction |
|---|---:|---|
| raw | 6 | Standardized ZIP, beds, baths, area, latitude, longitude. Pooled ridge with task residual ridge and local intercepts. |
| projected | 6 | Same graph and queries as raw. Only the training initialization changes. |
| indicators | 8 | Flag zero area and zero beds. Set standardized area to zero when absent and standardized beds and baths to zero for zero-bed rows. Keep both flags. |
| spatial | 8 | Replace numeric ZIP in indicators with a supervised location coordinate trained across other dates. |

**Location coordinate.** Fit a ridge trend with penalty 8 separately within
each date on its centered training prices and indicator design. For each
destination date, fit one kernel ridge predictor to the residuals from the
other four days' training rows. Its diagonal penalty is 1. The kernel combines
ZIP equality and two Gaussian terms on standardized latitude and longitude,
`0.4 I(same ZIP) + 0.6 exp(-d²/0.12) + 0.4 exp(-d²/1.5)`.
Divide the predictions by their standard deviation on the destination
training design with a floor of 1e-8. The exact same fitted map is used on
that day's training and query rows. Changing that day's training prices
cannot affect its own coordinate. Training labels do enter other days'
coordinates. These are supervised features.

**Projected initialization.** Fit the ridge start on training data with
numeric ZIP and the spatial design. Keep the six original linear slopes
and intercept in the task term. Move the difference between the augmented
fit and the original-coordinate prediction into each training row's
intercept, then add the specified residual fraction. This preserves
the augmented starting predictions on training rows. The projected model
never uses augmented query features. The prior is shared across profiles
and both methods. This reduces duplicate kernel computations.

The full, global-only, local-only and unoptimized starting predictors
select independently by validation RMSE over the same fourteen profiles,
keeping the first tie. Each optimized fit uses at most three outer and two
inner steps. MMTPL uses p = 1. Its local updates use a fraction of 0.2
before the ordinary objective check. In the full and local arms each
profile begins with identical sample coefficients. The earlier full-model
control in `prior` uses [tune.py](tune.py) with eight fixed and six TPE
evaluations. Candidate counts agree across workflows, although initialization,
CPU work and iteration schedules differ.

## Reading the results

`trials.csv` records each validation loss, configuration and objective
endpoints. `test.csv` includes only the selected predictors. In `summary.csv`,
`full` is the complete model mean and `sd` is its sample standard deviation.
The `raw` and `prior` columns refer to the full models with the same method
on identical splits. Each difference is full minus control. Strict wins and
ties are separate. `beats_both` counts splits where full strictly beats
both independently tuned restrictions on the same metric. `also_beats_start`
requires also beating the independently selected unoptimized predictor.
The splits reuse underlying data and win counts are descriptive.
