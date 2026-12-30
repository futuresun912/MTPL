# Joint validation of prediction and structure

[structure17.py](structure17.py) tests a shared partition proposal and a
validation rule for MMTPL. This synthetic extension assumes aligned tasks
with task-wide slopes and varying intercepts. All primary comparisons use
the same training graph and the same geometric median prediction rule.
The tree only generates candidate factors during training.

## Model candidates

Start from the [v16 experiment](structure16.md), including its warm start,
two powers, four strengths and exact objective checks. Keep each v16
polished model as a selectable checkpoint.

1. Subtract the common-within-task warm slopes from the training responses,
   retaining the intercepts. Fit multi-output least-squares regression trees
   to the remaining responses against all nonconstant design columns except
   the intercept. Try one region and leaf budgets from two through the floor
   of the square root of the training size n. Use at least the larger of
   two and floor(log n) examples per leaf. Fix the tree random state to zero.
2. For each partition, subtract leaf means from features and responses.
   Estimate per-task slopes with a ridge of 0.000001. Order features by the
   norm of their slope vector divided by the square root of the corresponding
   diagonal of the inverse regularized Gram matrix. Refit every prefix of
   this ranking including the empty one. Use the smallest training score

       n log(max(RSS / n, 1e-12)) + (number of slopes + 2 × leaves) log n

   RSS sums squared residuals across tasks. The BIC-style penalty counts each
   feature once and charges for each split and intercept. This heuristic
   uses no hidden support, region labels or true number of groups.
3. Encode the fitted slopes in the feature factors and use unit task
   loadings for the selected features. Local rows store only the fitted
   regional intercepts. This gives an admissible MMTPL candidate with all
   nonzero graph differences in its final coordinate. For each power and
   strength, balance the two factors column by column. For a positive
   reciprocal scaling c, the cost in each nonzero column is cU + V/c.
   U is its factor penalty and V includes its loading penalty, plus all
   fusion cost for the intercept column. Use the minimizer √(V/U).
4. Also try shrinking the balanced local intercepts. With current local
   predictions z, residuals r after task slopes and balanced intercept
   loading plus fusion penalty L, minimize the squared norm of r − αz
   plus αL over [0, 1]. Use the clipped ratio (zᵀr − L/2) / (zᵀz), or
   zero for zero energy. Both proposed checkpoints must **independently**
   reduce the original unsmoothed objective relative to the matched v16 fit
   to enter validation. No additional alternating steps follow selection.

## Selection

The v16 policy selects by validation RMSE among the original four
strengths per power. The error policy applies the same rule after adding
the accepted checkpoints. The compact policy uses this expanded grid
and allows at most one estimated standard error above the best validation
RMSE. Among eligible models it minimizes the mean number of distinct
coefficient rows per task plus the number of globally active slopes.
It breaks ties by validation error. The complexity measure favors sparse,
nearly piecewise-constant solutions without requiring labeled groups.
The two expanded policies can score more candidates than v16. They share
one grid and incur the same fitting cost.

Estimate the standard error from validation rows. For each task divide
the centered squared errors by twice its RMSE, treating perfect fits as
zero. Average these influences within each row, then divide their sample
standard deviation by the square root of the validation size. This
delta-method tolerance is a selection heuristic. It preserves within-row
task dependence and offers no post-selection confidence guarantee.

For each policy, report each fixed exponent and also let validation choose
between them (fixed = 0 in the logs). Ties use the first accepted candidate
in grid order. Freeze all decisions before evaluating the test block and
hidden structure. Seeds 1700010–1700015 served for development. The
primary experiment uses 1740270–1740289, with the v16 generator, nested
training sizes and identical 200-row validation and 200-row test blocks.

## Primary results

Means over 20 paired seeds. Each pair gives the v16 validation policy
followed by the compact policy, both selecting the exponent. The first
two measures reward higher values. RMSE and the number of fitted groups
refer to test predictions and training coefficients respectively.

| Train | Noise | Group ARI | Support F1 | Groups | Test RMSE |
|---:|---:|---:|---:|---:|---:|
| 100 | 0.15 | 0.6054 / 0.9996 | 0.8643 / 0.9857 | 23.32 / 4.03 | 0.4420 / 0.4497 |
| 100 | 0.45 | 0.6278 / 0.9949 | 0.7186 / 0.9804 | 20.78 / 4.05 | 0.6389 / 0.6286 |
| 200 | 0.15 | 0.4406 / 1.0000 | 0.8571 / 1.0000 | 61.42 / 4.00 | 0.4167 / 0.4199 |
| 200 | 0.45 | 0.6308 / 0.9993 | 0.6978 / 1.0000 | 34.52 / 4.00 | 0.6137 / 0.6040 |

The compact policy selected 0.5 in only 6 of 80 cases. The fixed-power
results in summary.csv show strong recovery for both powers. The gains
mainly reflect the additional structural assumption. Mean RMSE improved
at higher noise and worsened at lower noise. The cases share random
draws within each seed.

## Sensitivity to region orientation

Use 20 additional seeds 1750270–1750289. In the axis condition the
generator is unchanged. In the oblique condition a Householder reflection
within the nine zero-slope coordinates spreads the grouping axis equally
across them. This generator-only operation leaves the raw response, support,
hidden labels, pairwise Euclidean distances and true linear effects
unchanged. The fitting code sees only the resulting features and responses.

The proposal control uses the unguarded sparse regional regression.
Its direct test RMSE routes queries through the fitted tree and evaluates
the task slopes plus the assigned intercept, without the MMTPL solver
or a geometric median. It shares the graph-based warm start. A separate
exploratory weighted column evaluates geometric median prediction after
multiplying each lookup coordinate by one plus eleven times its training
tree feature importance. This changes only the query neighbor distances,
keeping the original coefficient evaluation, fitted models and validation
decisions. Both v16 and compact receive the same lookup transformation.

The following exploratory means weight all four sample-size and noise
conditions equally within each orientation. The direct tree control
shares the unguarded proposal's training coefficients.

| Orientation | Arm | ARI | F1 | RMSE | Weighted RMSE | Direct tree RMSE |
|---|---|---:|---:|---:|---:|---:|
| Axis | v16 | 0.5522 | 0.7715 | 0.5309 | 0.4274 | |
| Axis | Compact | 0.9981 | 0.9929 | 0.5265 | 0.4173 | |
| Axis | Proposal | 0.9981 | 0.9929 | 0.5323 | 0.4188 | 0.3621 |
| Oblique | v16 | 0.5339 | 0.4559 | 0.5374 | 0.6630 | |
| Oblique | Compact | 0.8690 | 0.6542 | 0.5495 | 0.6721 | |
| Oblique | Proposal | 0.8185 | 0.9549 | 0.5465 | 0.6615 | 0.7864 |

Direct tree routing was strongest on the axis-aligned generator and
weakest under rotation. With oblique boundaries the compact policy
still recovered groups better than v16 but increased test RMSE. The
unrestricted proposal recovered support more accurately than compact
under rotation. Weighted lookup helped only on axis-aligned data and
remains diagnostic. The near-perfect primary recovery is specific to a
favorable generator and cannot establish an advantage of p = 0.5.

## Reproduce

Use Python 3.10+, NumPy, SciPy and scikit-learn. No data download is
required. The reference run used scikit-learn 1.8.0, single-threaded
BLAS and the [v16 native kernels](speed16.md). Keep the same numerical
environment for exact replay. Use a fresh output directory.

~~~sh
out=results/structure17
python bench/structure17.py --check
python bench/structure17.py --run --out "$out"
python bench/structure17.py --summarize --out "$out"
python bench/structure17.py --audit --out "$out"
python bench/structure17.py --replay --out "$out"
~~~

The main study writes trials.csv and tests.csv. The follow-up writes
diagnostic.csv. Summarize creates summary.csv and diagnostic_summary.csv
once. In the main summary delta is the mean paired change from the
corresponding v16 policy, and higher and lower count strict changes.
The audit verifies the main trial grid, loss guards, validation choices,
reported complexity, score consistency, diagnostic coverage and both
summaries without refitting. Exact replay also refits the first seed for
each primary condition and each follow-up orientation. The diagnostic
records retain the selected models' scores and identifiers only.
