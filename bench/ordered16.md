# RF1 file-order holdouts for MMTPL

[ordered16.py](ordered16.py) models changes relative to the current
reading. [damping16.py](damping16.py) optionally attenuates the changes.
These are RF1-specific extensions. Keep this stress test separate from
[random interpolation](joint16.md) and the published benchmarks. RF1
provides lagged measurements, but the file does not establish a complete
chronology of physical timestamps.

## Use the model

With the bench directory on the Python path, supply finite arrays with
one observation per row. The 64 columns are eight gauges at lag zero,
then at lags 6, 12, 18, 24, 36, 48 and 60. The eight targets are in
the same gauge order. Fit only on earlier rows, with separate validation
and test blocks.

~~~python
from damping16 import calibrate, predict

model = calibrate(x_train, y_train, x_valid, y_valid)
predictions = predict(model, x_test)
raw = predictions['joint']
adjusted = predictions['calibrated']
~~~

This path skips the local comparison and older models. It fits two
strengths and returns all three increment rules plus persistence.
The raw predictor uses the original geometric median rule for increments.

## Fit and controls

- Subtract each current reading from its future target. Use 56 features
  obtained by subtracting lagged inputs from current readings, divided by
  their training standard deviations (floor 0.00001) and clipped to ±4.
  Keep zero changes at zero. Append an intercept. The model can carry the
  current level outside the historical range without extrapolating a fitted
  slope on that level.
- Start with four weighted multi-output ridge solves, without intercept,
  penalty equal to the number of rows. Start with unit weights. For each
  subsequent solve, compute the RMS residual r across gauges in training
  increment standard deviation units, with the same floor. Use row weight
  min(1, 0.65 / (r + 0.000001)). The ridge control uses the final slopes.
  The warm model adds 1/64 of each residual to the local intercept.
- Apply the existing p = 1 MMTPL solver to these increments with its usual
  unsmoothed objective check. Use initial fusion cost 1/64 or 1/4 of
  training increment energy for the joint model. Use these same two
  penalty coefficients in the local control that folds the task rows into
  sample loadings at initialization. Fit up to three outer iterations
  with step fraction 1/32. Select the first validation RMSE minimum per
  arm. Restore the current levels before scoring. The current-only
  predictor is called persistence.
- Development used nine earlier validation blocks of length 200 ending
  at exclusive offsets 1500 through 3900 in steps of 300. Each training
  set samples 500 earlier rows using seed 1600000 plus the endpoint and a
  gap of 120. We compared raw levels, consecutive and current-relative
  differences, centering, robust weighting, ridge scale, step fraction
  and local initialization. The final two-strength grid is fixed.
- Repeat the [v14 and v15 controls](river15.md) on the same rows.
  Validation now computes RMSE even when a gauge is constant. The
  original eight p = 1 control results agree with the archived v15
  records within 1e-9 on all reported errors.

## Windows and follow-up

Take the eight v15 test endpoints, equally spaced from 4562 to 9125
with integer truncation. Each split samples 500 rows without replacement
from the prefix preceding 200 validation rows and a test interval.
Leave 120 unused rows between each pair of partitions. Seeds start at
1550270 for the original windows and 1610270 for shifted windows.
Shift the latter endpoints back by 260. Both use 200 test rows.

After inspecting these results we added two diagnostic predictors and
eight more windows ending 465 rows before the original endpoints. These
extra windows use 160 test rows and seeds starting at 1630270. The 24
test intervals are disjoint. Their lag histories can overlap. Rows also
recur in training and validation across splits. The follow-up is
exploratory and the intervals are dependent.

1. For each query and gauge, damp the predicted change by the smaller of
   one and twice the range of the eight observed readings divided by the
   training increment standard deviation. This multiplier was chosen on
   the earlier development blocks. A flat history predicts no change.
2. Optionally multiply the damped change by a per-gauge scalar in [0, 1].
   For validation predictions d after damping and observed increments z,
   use the clipped ratio of dᵀz to dᵀd, or zero when the denominator is
   zero. These scalars use the same validation rows as strength selection.
   Apply the resulting predictor to the untouched queries.

## Results

Means of eight window scores per row. Report all gauges for RMSE and MAE.
NMSE divides each gauge MSE by its within-window sample variance, omitting
only variances at most 1e-15. The omitted counts out of 64 are 4, 0
and 2 for original, shifted and extra windows respectively. Small positive
variances can dominate NMSE.

| Windows | Predictor | RMSE | NMSE | MAE |
|---|---|---:|---:|---:|
| Original | Persistence | 7.4278 | 2.5251 | 5.8537 |
| Original | v14 | 9.6601 | 37.1951 | 7.8224 |
| Original | v15 | 11.2983 | 81.6426 | 8.9600 |
| Original | Warm | 5.8380 | 5.5663 | 4.6918 |
| Original | Local | 5.8334 | 5.6376 | 4.6938 |
| Original | Joint | 5.8322 | 5.7564 | 4.6950 |
| Original | Range | 5.6345 | 2.2851 | 4.5114 |
| Original | Calibrated | 5.8515 | 2.1727 | 4.6520 |
| Shifted | Persistence | 9.0649 | 2.5476 | 6.9700 |
| Shifted | v14 | 19.3042 | 153.7342 | 17.1948 |
| Shifted | v15 | 23.3089 | 317.6447 | 20.9603 |
| Shifted | Warm | 7.6107 | 3.3393 | 5.8368 |
| Shifted | Local | 7.6044 | 3.3579 | 5.8320 |
| Shifted | Joint | 7.6032 | 3.3900 | 5.8305 |
| Shifted | Range | 7.4916 | 2.5304 | 5.7492 |
| Shifted | Calibrated | 7.5013 | 2.2878 | 5.7004 |
| Extra | Persistence | 7.4613 | 2.7173 | 5.6463 |
| Extra | Joint | 6.6438 | 11.8506 | 5.0475 |
| Extra | Range | 6.5758 | 2.8235 | 4.9900 |
| Extra | Calibrated | 6.4442 | 2.4432 | 4.8223 |

The main RMSE gain over v15 comes from the offset, representation and
initialization. Joint fitting changed mean RMSE by less than 0.01 from
warm and increased mean NMSE in both main suites. Calibration improved
mean NMSE over persistence in each suite, but increased original-window
RMSE relative to the raw joint fit. Damping and calibration are additional
prediction steps. These comparisons do not isolate a benefit of joint
optimization or reproduce a published forecasting result.

## Reproduce

Use the [RF1 cache](DATASETS.md) and [native environment](speed16.md)
from the repository root. Keep a consistent numerical environment for
exact replay. Each suite is generated once in a fresh output directory.

~~~sh
out=results/ordered16
for action in test original shifted summarize audit replay
do
    python bench/ordered16.py "$action" --out "$out"
done
for action in test run summarize audit replay
do
    python bench/damping16.py "$action" --out "$out"
done
~~~

Audit reads existing CSVs without data downloads. It verifies the
validation decisions and loss histories of the two increment fits,
reconstructs window scores from per-gauge statistics and checks the
summaries. The damping audit checks validation scalar calculations,
test interval coverage and agreement of the common baselines. Replay
additionally fits the first split of each suite and compares exact
records, including the historical controls in the main study.
