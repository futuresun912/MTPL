# MMTPL on Computer with a robust training prior

Run from the repository root with the [search dependencies](TUNING.md).
[Optional C++ libraries](PAIRED.md) accelerate the same graph operations and
[Weber prediction](REFINEMENT.md). Both versions use the same 13 features
plus an intercept, train/validation/test counts of 14/4/2 per student,
MMTPL objective with p = 1, and prediction rule. In the main comparison, validation and test
rows are never added to the training set.

~~~sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python bench/computer5_test.py
for seed in 60270 70270 100270 150270
do
    python bench/paired_levels.py Computer --seed "$seed" --out results/computer/v4
    python bench/computer5.py --seed "$seed" --out results/computer/v5
done
python bench/computer5_audit.py results/computer
~~~

Each command runs ten consecutive seeds and requires fresh output paths.
The first three batches reuse the v4 partition seeds and are pooled as
reference in the default audit. The all rows include every seed. The fourth batch
uses new partitions of the same students. For either version, full,
local-only and global-only fits each get eight fixed profiles and six TPE
trials, three outer steps and two inner steps. Each selects the earliest
minimum validation RMSE independently. Adaptive proposals may differ.
The audit checks first-minimum selection, matching fixed search fields,
trial counts, finite scores, objective endpoints and the number of excluded
tasks. Negative deltas in comparison.csv favor the v5 full fit. NMSE
excludes tasks with two identical test scores, so its coverage is partial.

## Initialization

Only 14 observations are available per task for 14 regression coefficients.
An unconstrained covariance can transfer unstable correlations. The v5
initializer standardizes each student's ratings about the pooled training
mean, using the square root of the weighted average of their variance
and the average within-student variance. The student weight is 1, and
the pooled weight is the profile's strength plus 0.25. The scale has a
floor of 0.25 rating units.

The initializer runs 20 rounds of Gaussian posterior updates for each
student and pools the means and covariance matrices across students.
Each update halves the off-diagonal entries of the estimated prior
covariance. After six Gaussian rounds, the subsequent updates use
Student-t precision weights with eight degrees of freedom. The weights
use the posterior expected squared residual, including uncertainty in
the student's linear coefficients. The task noise update includes four
or eight pseudo-observations of pooled residual variance.

The resulting coefficients return to the original response scale before
the common MMTPL factorization and local residual initialization. Full and
local-only fits start with identical sample coefficients at matching
settings. Each level uses the [scalar balancing step](PAIRED.md) after
applying its structural restrictions. Subsequent MMTPL updates use
the original unweighted squared errors. No prior, outlier correction or
rating clipping is applied during prediction.

The pre_rmse, pre_mae and pre_nmse columns evaluate the unoptimized
starting predictor at the settings selected for the optimized model.
That control is conditional on selection. A gain over v4 can reflect
either the new start or the effect of balancing. Inspect both the initial
predictor and the level comparisons before attributing the gain to
personalization.

## Supplementary refit after model selection

~~~sh
python bench/computer5_refit.py results/computer
python bench/computer5_audit.py results/computer --refit
~~~

This optional run uses the same partitions and reads only the v5 trials
for selection. The first minimum validation RMSE identifies a profile
for each level and seed. Re-estimate input standardization, training
response statistics, graph and model from scratch on the 18 combined
training and validation rows per student. There is no additional search.
Score on the original two test rows only after all three refits finish.
This represents a 90% final training budget. Report it separately from
the 70% study. The refit_comparison.csv file compares full refits to
the original v5 full fit, both ablated refits and the new starting model.
