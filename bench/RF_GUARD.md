# RF1 gradient stabilization and paired ablation

This optional experiment uses the full PR RF1 design, the original p=1 objective
and all held-out observations. A rare large training target can distort the
local residual gradients on adjacent edges. RMSE can hide this effect on a
low-variance gauge.

1. Use the [shared split and input handling](REFINEMENT.md) from the existing
   RF1 benchmark. Fit scales, the five-neighbor graph and the ridge estimate
   on training data. The split sizes are 6,388 / 1,824 / 913.
2. For each task, compare its training response range to twice its central
   99.6% range. When the range exceeds that threshold, estimate **initial
   derivatives only** with a proxy bounded by the training 0.2% and 99.8%
   quantiles. Bound each affine correction norm at its training 90th percentile
   in that task. Adjust the intercept to keep the initial prediction at each
   training center unchanged. The original responses enter the ridge fit,
   center residuals, every optimization step and every metric.
3. Run four fixed trials and four additional Optuna TPE proposals per mode.
   The first trial retains the earlier stabilized start. The other fixed trials
   use the selective guard with three different regularization settings. TPE
   can choose either initializer. The earlier ordinary search uses different
   initializers, parameter ranges and a different score. Both workflows use
   eight fits, with up to four outer and three inner updates per fit.
4. Minimize validation RMSE plus a quarter of the median training task standard
   deviation times the square root of validation NMSE. Resolve ties by trial
   order. Report unmodified test RMSE, NMSE and MAE after selection. The
   selected row includes the eight task-specific error ratios.
5. In local-only mode absorb each task-wide coefficient into its local rows
   before freezing the global coefficients at zero. This preserves the full
   model's initial predictions at common settings. Reuse the split, graph,
   four fixed candidates, search ranges, score, TPE seed and update budget.
   Subsequent TPE proposals may differ because each mode uses its own
   validation trajectory.

## Reproduction

Install the [dependencies](TUNING.md). If using the [optional C++ libraries](REFINEMENT.md),
rebuild `large_step.cpp` to include `large_step_local`. Without shared libraries
both models use NumPy and SciPy. Use a fresh output directory.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python bench/test_rf_guard.py
for seed in 60270 70270 100270
do
  python bench/tune_large.py RF1 --seed "$seed" --out results/rf_guard
  python bench/rf_guard.py --seed "$seed" --out results/rf_guard
done
python bench/audit_rf.py results/rf_guard --cache .cache
```

The audit also accepts disjoint files from concurrent jobs covering the same
seeds. It checks seed/mode coverage, finite error metrics, first-minimum
selection, objective endpoints and agreement with the mean of the eight
task NMSEs. In `rf_summary.csv`, `optuna` means the ordinary tuning workflow,
`full` and `local` refer to the new searches, and deltas subtract the named
baseline. A negative delta favors the row's model. The first two batches
reuse earlier partitions. The third uses new partitions of the same data.

The optional audit flag `--cache` adds a post-hoc tail diagnostic in
`rf_tails.csv`. Count a target outside the training 0.2%–99.8% interval
by more than the interval width as extreme. Report the training and test
maxima for the second task (NASI2), which has a large isolated reading.
This diagnostic does not feed into model fitting or selection.

These are random holdouts with overlapping time windows. The results measure
interpolation and do not establish accuracy on a chronological forecast.
A rare event present only in a test split can still yield high NMSE. Check
the worst split and the task ratios alongside the mean. The guarded workflow
changes multiple settings at once, so a difference from the ordinary study
cannot be attributed to derivative bounding alone.
