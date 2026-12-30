# Small-sample RF1 with aligned lag histories

[river19.py](river19.py) is an optional MMTPL extension for the eight
RF1 gauges. The two experiments ask whether aligning histories helps
interpolation, and whether a held-out choice of warm start, graph power
and fusion strength works on file-order windows separated by gaps.
The algorithm needs no row index or timestamp at inference.

**Use this extension for random interpolation only.** Averaged over 24
gap-separated file-order windows, the error was much higher than
the existing damped increment model. For file-order prediction use
[damping16.py](damping16.py) as shown below. Neither prediction rule
changes the MATLAB defaults.

## File-order prediction

Supply finite training, validation and query arrays of shapes
(n, 64), (v, 64) and (q, 64). Training and validation targets have
shapes (n, 8) and (v, 8). Use original units, preserve the gauge and
lag order described below, and leave gaps between blocks to prevent
overlapping histories. This example uses a 120-row gap between
successive blocks and returns (q, 8) predictions without test targets.

~~~sh
PYTHONPATH=bench python -P - <<'PY'
import damping16
from river19 import data
x, y = data('RF1', '.cache')
tr, va, te = damping16.window_ids(len(x), 'original', 0)
tr = tr[:200]
model = damping16.calibrate(x[tr], y[tr], x[va], y[va])
predictions = damping16.predict(model, x[te])
print(predictions['range'].shape, predictions['calibrated'].shape)
PY
~~~

The range rule limits each predicted increment using the span of
recent readings from that gauge. The calibrated rule also uses a
validation-fitted multiplier per gauge. The range rule had lower
average RMSE on these windows. Calibration had lower NMSE and MAE.
Keep the choice separate from the final test set.

## Random interpolation example

With the [RF1 input file](DATASETS.md) in the local cache, run from
the repository root. This example uses Python 3.11 or later for -P.

~~~sh
PYTHONPATH=bench python -P - <<'PY'
from river19 import data, indices, train
x, y = data('RF1', '.cache')
tr, va, te = indices(len(x), '100', 1930270)
model = train(x[tr], y[tr], x[va], y[va])
prediction = model.predict(x[te])
print(model.arm, model.trial, prediction.shape)
PY
~~~

Pass raw, finite rows in the RF1 order. Each row contains eight blocks
of eight readings, from the current readings to those 6, 12, 18, 24,
36, 48 and 60 hours earlier. Responses are the eight future levels.
Keep training, validation and test sets disjoint. Use at least seven
training rows with positive increment and graph energy. Predictions
are in the original units. The trial is −1 for the warm start, 0 for
weak fusion and 1 for strong fusion.

## Estimation

1. Pool each gauge's readings across the eight training lag blocks.
   Subtract its median and divide by the 95th minus 5th percentile
   spread divided by three, with a scale floor of 10⁻⁵. Clip the result
   at ±6. For the persistence offset use the raw current reading, falling
   back to the training median beyond eight scale units. Standardize
   each response increment above that offset by the same scale.
2. Write X for the standardized design without the intercept, R for
   the increments and n for the training count. Form the kernel
   Kᵢⱼ = exp(−(‖xᵢ−xⱼ‖₂ / 8)^(3/2)). The initial task slopes
   B = (4/n) Xᵀ (K + 0.001 I + (4/n) X Xᵀ)⁻¹ R are the linear component
   of a ridge fit using a sum of two kernels. Initialize each local
   intercept to its remaining increment and add a zero intercept to B.
   The resulting coefficients interpolate the training responses.
   Use feature factors √(1 + |Bᵀ|) and divide task slopes by these
   factors. The factor on the intercept is one.
3. Use the same MMTPL graph, factors and warm pair for p = 1 and 0.5.
   Each power gets two strengths, 1/64 and 1/4, multiplied by training
   response energy and divided by the corresponding initial graph norm.
   Use [the v9 base penalties](power9.py), two inner iterations, at most
   three outer updates and step fraction 1/16. Each accepted step
   preserves or decreases the actual objective for that configuration.
4. For a query z with intercept, interpolate the fitted coefficient
   differences from B using the row k(z, X)(K + 0.001 I)⁻¹. Restore B,
   evaluate the resulting slopes on z and undo response scaling and the
   offset. This gives the kernel prediction. Reuse one factorization
   per training set. Smoothing in this step uses the effective fitted
   coefficients, so alternate representations of the same coefficients
   yield equivalent predictions.
5. Compare each query history to each training history at shifts h
   from −24 through 24 hours in six-hour steps. Let Dᵢ(h) be the mean
   squared standardized discrepancy over the gauge pairs at matched
   lags. Compute weights proportional to
   (0.0001 + minₕ [Dᵢ(h) + (0.05 h / 24)²])^(−5/2) across training rows.
   Average the model's fitted training levels with these weights.
   Give this estimate weight
   exp(−minᵢ,ₕ [Dᵢ(h) / 0.125² + (0.6 h / 24)²]) and give the
   kernel prediction the remaining weight. Only input histories enter
   either weight. There is no matching to the query's future response.
6. Minimize mean per-gauge validation RMSE over the warm prediction
   and four fits with alignment enabled. Exact ties favor the first
   candidate in warm, one weak, one strong, half weak, half strong
   order. The separate one and half results each use their own
   validation-selected strength.

This design targets small samples. It uses dense quadratic kernel
storage and cubic solves. Direct prediction batches up to 256 queries.
The data-specific priors and prediction rule differ from the journal
protocol. Development used validation splits from seeds 1900000 through
1900007 for kernel, distance and shift settings.

## Random interpolation

The 20 seeds 1930270–1930289 each give 100 and 200 nested training
rows with the same 200 validation and 200 test rows. [half18](half18.md)
reruns the v15 scaled controls and the v18 methods on these splits.
The table shows means over seeds. The last column counts strictly
lower RMSE for the selected v19 model against the named row.

| Rows | Predictor | RMSE | NMSE | MAE | Wins |
|---:|---|---:|---:|---:|---:|
| 100 | v15 half | 7.10016 | 0.09963 | 4.29794 | 14 |
| 100 | v18 path | 7.08556 | 0.10049 | 4.22146 | 14 |
| 100 | v19 warm | 6.82851 | 0.09080 | 3.75208 | 18 |
| 100 | v19 one | 6.82787 | 0.09078 | 3.75162 | 13 |
| 100 | v19 half | 6.82734 | 0.09077 | 3.75128 | 3 |
| 100 | v19 selected | 6.82733 | 0.09077 | 3.75128 | — |
| 200 | v15 half | 5.81966 | 0.06424 | 3.35043 | 18 |
| 200 | v18 path | 5.75335 | 0.06162 | 3.22727 | 18 |
| 200 | v19 warm | 5.13881 | 0.04717 | 2.61105 | 9 |
| 200 | v19 one | 5.13868 | 0.04717 | 2.61123 | 8 |
| 200 | v19 half | 5.13865 | 0.04716 | 2.61180 | 7 |
| 200 | v19 selected | 5.13856 | 0.04716 | 2.61154 | — |

Using the same selected fits without alignment yielded 7.23355
and 5.59782 RMSE. The five-neighbor geometric median on those fits
gave 8.23675 and 7.59649. These two diagnostics retain the checkpoint
selected with alignment. The warm-only model achieved almost all of
the gain. The half-power fit beat the linear-power fit 15/20 and 8/20
times with mean RMSE reductions of just 0.000531 and 0.000040. These
results give limited evidence for an advantage of the exponent.

Random rows can share measurements in their lag histories, and a
target reading can occur as a feature at a different time. Matching
overlapping histories can be particularly effective here. Repeated
splits also share data. These observations limit any interpretation
of the gains as evidence for forward prediction.

## Transfer to file-order windows

Use the first 100 and 200 rows from each training draw in the
[v17 file-order comparison](ordered17.py). The 24 nonoverlapping
test intervals contain 4,480 rows in total for each size. There are
200 validation rows per window and 120 unused rows between successive
blocks. Mean scores give each window the same weight. In six
gauge-window combinations the target variance is effectively zero.
Only the NMSE averages omit those combinations.

| Rows | Prediction rule | RMSE | NMSE | MAE |
|---:|---|---:|---:|---:|
| Both | Persistence | 7.98468 | 2.59666 | 6.15666 |
| 100 | v16 range | 6.69997 | 2.89150 | 5.20992 |
| 100 | v16 calibrated | 6.70418 | 2.49588 | 5.18100 |
| 100 | v19 selected | 11.62466 | 97.33255 | 10.09904 |
| 200 | v16 range | 6.62777 | 2.68881 | 5.12824 |
| 200 | v16 calibrated | 6.65214 | 2.37211 | 5.10351 |
| 200 | v19 selected | 11.42445 | 229.82502 | 9.84478 |

The selected interpolation rule beat range damping on RMSE in one
of 24 windows at each training size. Removing alignment yielded
11.62753 and 11.42398 RMSE. The poor transfer persists without
alignment. This stress test concerns file order. No timestamps are
reconstructed from the measurements.

## Reproduction and checks

Use the [Python environment](SLOPES.md), the data guide and the
[native kernels](speed17.md) for exact replay. Choose a fresh output
directory. The checks and offline audit require no raw data.

~~~sh
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
out=results/river19
python bench/river19.py --check
python bench/river19.py --run 100 --out "$out"
python bench/river19.py --run 200 --out "$out"
python bench/river19.py --run windows --out "$out"
python bench/river19.py --summarize --out "$out"
python bench/river19.py --audit --out "$out"
python bench/river19.py --replay --out "$out"
~~~

For each size, three v18 tables preserve the original controls.
The new trials file records validation scores, fusion strengths
and objective traces. The tests file identifies the chosen arm and
strength. The summary contains paired random-split means, sample
standard deviations and changes relative to each named arm. Negative
selected_minus_arm favors the selected predictor. For ordered data,
gauges.csv contains per-gauge losses and windows.csv summarizes the
reconstructed metrics. Both summary files count strict selected wins
against the named row. The audit checks arm and split coverage,
validation choices, descent, matched initial costs and summaries.
Replay additionally refits the first random seed at each size and
the first window of each of three batches at each size.
