# RF1 warm starts and ordered validation for MMTPL

Use this optional study to compare an edge-normalized warm start with
[task-specific starts](power14.md). It retains the original training
loss, regularizers, prediction rule and feature dimension. The
initializer and split diagnostics are post-publication extensions.
All sizes here count shared rows per task. This experiment does not use
the 70/20/10 full-dataset protocol.

## Initialization

Start with a shared solve for eight ridge regressions. Its penalty is
0.1 times the training size with a factor of 0.01 on the intercept.
For each training center, stack differences to its neighbors in the
symmetrized training graph, forming D for standardized features and R
for the ridge residuals. Divide each row of D and R by the same quantity,
the square root of the original squared feature distance plus 0.00002.
Fit a local gradient G by minimizing

    ||D G - R||_F² + 0.05 ||G||_F²

Use the smaller of the primal and dual systems. All outputs share the
same matrix and the batched solve groups centers by degree. Subtract
the fitted slope contribution at the center from the local intercept.
The warm model then matches the training labels up to roundoff even on
a duplicate input. The predictor at an unseen point still uses the
weighted geometric median of neighboring coefficient vectors.

This experiment gives each edge its own scale. The older stabilized
prior uses one ridge magnitude per center plus a task-level cap. Without
that cap some v15 slopes can extrapolate poorly, especially with fewer
training rows. Development used training and validation on seeds
1500020–1500026, including comparisons with kernel derivatives and
wider neighborhoods.

From the same pair of factors, try two fusion strengths for each of
p = 1 and p = 0.5. As in v14, the initial fusion cost is 1/64 or 1/4
of the centered training response energy. Allow at most three
alternating iterations per fit with the original objective safeguard.
Select the lowest validation RMSE for each exponent, preferring
the weaker penalty on ties. The warm predictor is scored separately
and appears just once in each test log with p = 1 as a placeholder.
It has no exponent-specific updates. Compare each selected fit with
both this diagnostic and the v14 validation-selected checkpoint.

The v15 workflow has a smaller search budget than v14. It skips the
guarded proposal, task-specific prior search and additional continuation.
Consequently a difference from v14 cannot be attributed solely to
normalizing edges. Timing measures process CPU for initialization,
training and validation of both exponents together. It excludes loading,
graph preparation, test evaluation and writing files. Each batch gets
a discarded warm-up. The versions can run separately under different
background load. Treat these times as descriptive.

## Splits

- Random holdouts share the original [preprocessing](half_pair.py).
  With seeds beginning at 1550270, reserve 200 test rows, 200 validation
  rows and nested training sets. Use 20 seeds at sizes 300 and 500,
  and the first 10 at 800, 1200 and 1800. Rows recur across seeds
  and their lag histories can overlap. This measures interpolation.
- The ordered stress test takes eight evenly spaced endpoints in the
  second half of the source file. Hold out the last 200 rows up to
  each endpoint for testing and the preceding 200 rows for validation,
  leaving 120 unused rows in between. Draw 500 training rows uniformly
  without replacement from the earlier prefix after reserving a second
  120-row gap. The gaps exceed the sum of the longest lag (60) and
  target offset (48) in row units. The file lacks timestamps to verify
  physical spacing. The endpoints have separate test blocks but reuse
  some history. Report this diagnostic separately. A constant test gauge
  contributes to RMSE and MAE and is counted in the undefined field
  for NMSE. Tiny positive variances above 1e-15 remain in NMSE.
- After observing the random 300 and 500 results, run a separate
  follow-up at those two sizes with seeds 1560270–1560279. Compare
  v14, the normalized start and a midpoint start. The latter averages
  each effective task and local coefficient with the corresponding
  coefficient of the v14 validation-selected warm start. It then
  refactors the result with the normalized start's task factors and
  fits one joint model at each strength. No predictions from the two
  fitted models are averaged. The same validation labels are used
  for the anchor and fusion strength. This comparison uses new splits
  of the same source, so it cannot establish external validity.

## Reproduce

Start in the repository root with the [data cache](DATASETS.md) and
[Python environment](SLOPES.md). The study itself needs no Optuna.
Keep the numerical libraries and optional native backends fixed for
exact replay. Use a new output directory.

~~~sh
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
out=results/river15
python bench/river15.py --check
for mode in v14 v15
do
  python bench/river15.py --run "$mode" --out "$out"
done
for mode in v14 v15 anchored
do
  python bench/river15.py --followup --run "$mode" --out "$out"
done
python bench/river15.py --replay --out "$out"
python bench/river15.py --followup --replay --out "$out"
~~~

For separate processes add --batch 300, 500, 800, 1200, 1800 or ordered
to a training command. Follow-up accepts only 300 and 500. Use --cache
to change the data location. Replay refits the first seed of every
batch and mode and checks exact non-timing records. Replace --replay
with --audit to check logs and summaries offline. That check verifies
coverage, first-minimum choices, recorded objective histories, matched
starting costs, NMSE coverage and score validity. It cannot reconstruct
individual predictions. The followup subdirectory stores the second
study. The summary fields delta and wins always compare the normalized
fit to v14. In the follow-up vs_joint and vs_v14 compare the midpoint
fit to each of those two alternatives.

## Stress case and training-only guard

A large normalized error on midpoint split 1560278 motivated a separate
check. The second training gauge included an extreme value in that split.
Use the [previous RF1 reliability rule](river10.py) to detect tasks
whose training standard deviation falls below one eighth of the median
or whose maximum absolute centered training target exceeds eight
standard deviations. Copy those tasks' complete v14 warm blocks,
including factors, instead of taking the midpoint. All tasks still
enter the original joint fit. No observations are removed, and the
reliability check never reads test labels.

Keep this known stress case separate from the ten additional seeds
1570270–1570279 at each training size. In both groups compare v14,
the unguarded midpoint and the guarded midpoint, holding the validation
budget and solver fixed between the latter two. The warm score always
has the placeholder p = 1. A guard can affect well-behaved tasks through
the joint graph. Do not pool the stress case into the new means.

~~~sh
out=results/river15/guard
python bench/river15_guard.py --run 300 --out "$out"
python bench/river15_guard.py --run 500 --out "$out"
python bench/river15_guard.py --replay --out "$out"
python bench/river15_guard.py --audit --out "$out"
~~~

The mask field in the trial logs lists eight flags in task order. The
offline audit checks that both exponents used the same decisions.
Replay refits the stress case and the first new seed at each size.
