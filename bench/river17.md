# RF1 adaptive shrinkage of local predictions

[river17.py](river17.py) adds optional prediction rules to the fitted
[MMTPL v16 model](joint16.md). It leaves the training graph, objective,
p = 1 and the two-strength validation search unchanged. Use it for
RF1 random-row interpolation. The contemporaneous readings and the
order of the gauges are specific to this dataset. The [file-order
study](ordered16.md) addresses a different task.

## Fit and predict

Use the common RF1 split and preprocessing functions from the bench
directory. Keep the unscaled first eight columns for the current readings.
The fit never receives the test block.

~~~python
from half_pair import prepare
from river15 import data, indices
from river17 import fit

x, y = data('RF1', '.cache')
tr, va, te = indices(len(x), '500', 1721270)
g, val, truth, test, targets, means = prepare(x, y, 'RF1', tr, va, te)
model = fit(g, val, truth, means, x[tr, :8], x[va, :8])
pred = model.predict(test[0], x[te, :8], guard=True)
~~~

The result has shape (number of queries, 8). The default direct path
skips all control fits. The optional guard defaults to off.

1. Fit the v16 model. Among the two candidate fusion strengths, retain
   the one with lower validation RMSE under the original geometric
   median prediction rule. All later steps use the same fit.
2. For each query, evaluate the neighboring effective coefficient
   vectors on the query itself. Use the same five-neighbor set with
   all ties at the boundary. Average these predictions with weights
   proportional to distance to power −4. With exact matches give
   equal weight only to the matches. Call the resulting prediction b.
3. Let s be each gauge's training standard deviation of target minus
   current reading, floored at 0.00001. Average the weighted variance
   of the local predictions divided by s² over the eight gauges to
   obtain V. Form a shared reliability adjustment R = ((d/4)² + V)/2,
   where d is the nearest distance in standardized feature space.
   Larger distance or larger disagreement increases R.
4. For each gauge and query let D = (b − current) R/(1 + R). Use
   prediction b − αD. For each gauge, learn α in [0, 1] on the same
   validation set used to choose fusion strength. Minimize squared
   validation errors plus 5s²(α − 0.5)². The solution is the ratio
   (sum D(b − target) + 2.5s²)/(sum D² + 5s²), clipped to [0, 1].
   This attenuates the change from the current reading more for
   uncertain queries while keeping the rule bounded.

## Protocol and controls

Development used validation data at seeds 1701000–1701007 and explored
distance powers, distance and dispersion scales, and regularization of
the gauge coefficients. For some comparisons we used one half of the
validation block to estimate the coefficients and the other to assess
them. The initial model selection had access to the whole validation
block. None of these development scores enter the reported results.

Each RF1 permutation reserves 200 test rows, then 200 validation rows
and nested training sets of 300 and 500 rows per gauge. The primary
comparison uses seeds 1720270–1720289. Splits reuse observations and
lag histories. The two sizes also share validation and test rows.

| Arm | Meaning |
|---|---|
| joint | v16 joint fit with its original geometric median predictor |
| pooled | Same fitted coefficients with distance-weighted averaging |
| fixed | Pooled prediction with α = 0.5 for all gauges |
| joint_adaptive | Pooled prediction with fitted α |
| weber_adaptive | Original geometry for the point prediction with the same R and a separately fitted α |
| folded_adaptive | Identical proposal folded into local rows before optimization, with fitted α |
| proposal_adaptive | Same prediction steps on the proposal before optimization |
| persistence | Predict each gauge's current reading |

All six raw [v16 controls](joint16.md) are retained. In particular,
joint versus folded after identical prediction steps measures the
increment from retaining task loadings during optimization. A change
from joint to joint_adaptive measures post-fit prediction alone.

## Follow-up on extreme predictions

The primary 500-row split at seed 1720277 included a training target
of 78.9 in a gauge with a training 99th percentile of 5.48. Several
neighboring local predictors extrapolated together. Their agreement
made the dispersion term small. This case motivated a separate,
exploratory guard. The full primary results retain this split.

For each gauge, expand the training target interval between its 1st
and 99th percentiles by one interval width on each side, flooring the
width at 0.00001. If the predicted level lies outside, use the current
reading when it is inside the interval and the training median otherwise.
Leave targets and the training objective untouched. The guard can miss
genuine peaks and has no guarantee under distribution shift.

The followup rows use seeds 1721270–1721289 with the guard fixed before
testing. Stress rows reuse those splits and add 50 training standard
deviations to just the first training target of gauge (seed modulo 8).
No input, validation or test value changes. These artificially perturbed
training runs are a sensitivity check. Keep them separate from results
on unmodified RF1.

## Results

Means over 20 paired splits in each row. Lower is better. Guarded
results on the primary splits are post hoc.

| Batch | Rows | Predictor | RMSE | NMSE | MAE |
|---|---:|---|---:|---:|---:|
| Primary | 300 | v16 joint | 4.59810 | 0.04483 | 2.29464 |
| Primary | 300 | Pooled | 4.25951 | 0.04127 | 2.10019 |
| Primary | 300 | Adaptive | 4.11495 | 0.03401 | 2.06307 |
| Primary | 300 | Adaptive + guard | 4.11495 | 0.03401 | 2.06307 |
| Primary | 500 | v16 joint | 3.02768 | 0.97625 | 1.49779 |
| Primary | 500 | Pooled | 2.78605 | 1.30629 | 1.36347 |
| Primary | 500 | Adaptive | 2.73601 | 1.10001 | 1.35524 |
| Primary | 500 | Adaptive + guard | 2.70251 | 0.01687 | 1.35148 |
| Follow-up | 300 | v16 joint | 5.25776 | 0.04664 | 2.41732 |
| Follow-up | 300 | v16 joint + guard | 5.25733 | 0.04591 | 2.41725 |
| Follow-up | 300 | Adaptive | 4.76638 | 0.62906 | 2.18596 |
| Follow-up | 300 | Adaptive + guard | 4.74692 | 0.03560 | 2.18456 |
| Follow-up | 500 | v16 joint | 3.45746 | 0.03247 | 1.59485 |
| Follow-up | 500 | v16 joint + guard | 3.45506 | 0.02286 | 1.59457 |
| Follow-up | 500 | Adaptive | 2.94971 | 0.66475 | 1.39842 |
| Follow-up | 500 | Adaptive + guard | 2.92560 | 0.01657 | 1.39654 |

Without the guard the adaptive rule lowered primary RMSE on 39 of
40 paired comparisons and MAE on all 40, but the mean 500-row NMSE
increased despite 18 of 20 improvements. In the follow-up, the
adaptive guard changed just 1 and 3 predictions out of 32,000 at
300 and 500 training rows, respectively. The guarded adaptive model
lowered all three errors on all 40 paired comparisons with v16,
including when v16 received the same guard. The small number of
interventions means that estimates of tail behavior remain uncertain.

Under artificial contamination, guarded adaptive RMSE averaged 5.71990
and 3.88192 versus 6.04234 and 4.33028 for guarded v16 at 300 and
500 rows. Only 13 and 14 of the 20 respective pairs improved on RMSE.

The corresponding folded local model with identical prediction steps
was nearly indistinguishable. Its three guarded follow-up means were
within 0.000002 of the joint means at both sizes. The results support
the prediction extension. They do not establish a separate advantage
from the joint optimization iterations.

## Reproduce

Start from the repository root with the [RF1 cache](DATASETS.md) and
[Python setup](SLOPES.md). Each size includes all three batches.
Use a fresh directory and the same numerical environment for exact
first-seed replay. A full run uses the two sizes below.

~~~sh
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
out=results/river17
python bench/river17.py --check
python bench/river17.py --run 300 --out "$out"
python bench/river17.py --run 500 --out "$out"
python bench/river17.py --summarize --out "$out"
python bench/river17.py --audit --out "$out"
python bench/river17.py --replay --out "$out"
~~~

Trials and tests contain the v16 controls, with trial −1 for derived
predictions that use an already selected model. Calibration records
the training change standard deviation, validation cross product
and squared norm of D and the fitted coefficient. Guard records
paired raw and protected errors plus the count of altered outputs.
In summary.csv choose one batch, size, metric and reference. The mean,
standard deviation and median describe each arm. Paired differences
are reference minus arm. Wins count strictly negative differences.
The loo_min and loo_max fields give the range of mean differences
after omitting one split at a time.

The offline audit checks coverage, v16 losses and choices, fitted
coefficients, guard baselines and summaries. It cannot reconstruct
individual predictions from the aggregate logs. Replay additionally
refits the first seed in each batch at each size and compares its CSV
records exactly. The data-free check exercises direct inference,
held-out response isolation, exact matches, fallback and corrupt logs.

## Does the interpolation rule transfer to ordered windows?

[ordered17.py](ordered17.py) reuses the 24 [v16 windows](ordered16.md).
These are exploratory comparisons on previously inspected windows of
the same file. They are neither independent samples nor a verified
forecasting benchmark. Each window uses 500 training rows, 200
validation rows and 160 or 200 test rows, with gaps of 120 rows.
The aggregate below weights windows equally.

Five validation gauge/window pairs had zero variance. The level model
now calculates only the RMSE used to choose the fusion strength in
[joint16.train](joint16.py). This keeps every validation gauge in the
score and avoids rejecting a candidate because an unused NMSE would
be undefined. The ordered benchmark reports RMSE and MAE for all
gauges. Only its NMSE excludes the six constant test gauge/window pairs.
The original random experiment still checks that all test NMSEs exist.

| Predictor | RMSE | NMSE | MAE |
|---|---:|---:|---:|
| Current reading | 7.98468 | 2.59666 | 6.15666 |
| v16 increment with range damping | 6.56729 | 2.54633 | 5.08354 |
| v16 increment with validation calibration | 6.59896 | 2.30121 | 5.05823 |
| v16 level predictor | 18.10447 | 200.24265 | 15.68243 |
| v17 adaptive level predictor | 11.74476 | 51.65774 | 9.84159 |
| v17 adaptive level predictor with guard | 11.73618 | 51.65402 | 9.83994 |

The guarded rule improved RMSE over the original level predictor
on all 24 windows, but lost to the range-damped increment predictor
on every window. It beat persistence only four times. Use the v16
increment path for this setting. The two methods have different
feature transforms and training targets.

~~~sh
out=results/ordered17
python bench/ordered17.py --run --out "$out"
python bench/ordered17.py --audit --out "$out"
python bench/ordered17.py --replay --out "$out"
~~~

The offline audit reconstructs all window scores, paired wins and
means from the per-gauge errors. Guard counts are checked for valid
ranges. Replay refits both models on all windows and compares each
record, including guard counts. Use the same libraries as the fitting run.
