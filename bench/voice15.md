# MMTPL with support-constrained center corrections

This optional Parkinsons study tests whether a sparse model can
reduce overfitting to the recording day. It keeps the [v14](voice14.md)
acoustic coordinates, graph, loss, prediction rule and four candidates
per pipeline. The projection and the choice of attenuation by split
protocol are post-publication extensions.

## Reproduce

Use [the dataset guide](DATASETS.md) and [Python setup](SLOPES.md).
Use a new output directory. The optional libraries must match for
exact replay. Omit them throughout for the NumPy implementation.

~~~sh
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
out=results/voice15
python bench/voice15_audit.py --check
for version in metric residual
do
  for batch in row day
  do
    python bench/voice15.py "$version" "$batch" --out "$out"
  done
done
python bench/voice15_audit.py --replay --out "$out"
python bench/voice15_audit.py --out "$out"
~~~

Training and replay accept an optional `--cache PATH`. For parallel
training, use separate versions, batches or disjoint seed ranges with
`--offset` and `--runs`. Replay records the split counts, variance minima and day overlap
from the source, then refits all arms and profiles on the first seed
of each version and batch. The final offline check needs the Python
dependencies and saved CSVs. It verifies the coverage, objective bounds,
support sizes, first-minimum validation choices, duplicate scores and
summaries. It cannot certify predictions without retraining.

## Experiment

* Row uses 20 seeds starting at 1510270 and the v14 within-subject
  random split. A test recording frequently has a training recording
  from the same subject and elapsed day.
* Day uses 20 seeds starting at 1520270. Within each subject, group
  by the integer part rounded down of the recorded elapsed time.
  Assign groups to train, validation or test with no shared day, and
  keep at least two test days per subject. Time is never an input.
* Both protocols represent interpolation for the same 42 subjects.
  Test days may precede training days. Some rows recur across splits.
  The shortlist comes from v13 validation on this dataset. Development
  compared candidate corrections using training and validation rows
  on seeds 1500270–1500274. Joint and local models have exactly the
  same candidates and attenuation settings within each protocol.

## Projection

Start at the corresponding [v12](voice12.md) dense joint or dense
local fit. As in v14, mask the two least active transformed slope
factors per subject. Let V be its original combined loading matrix
and C the within-subject median of V's slopes with a zero intercept.
Use the following proposal before pruning.

1. Start at s C + t (V − C). For row interpolation, s = t = 1.
   In development, holding out days favored stronger shrinkage,
   so fix s = 3/4 and t = 1/2 for the grouped protocol. The joint
   arm assigns s C to its task rows, excluding masked coordinates.
   The local arm keeps its task rows fixed at zero.
2. Reserve all local intercepts and, for the joint arm, every task
   position including zeros. Spend the remaining portion of 3N on
   local slope entries with the largest |b a| sqrt(1 + x²), combining
   the effective slope magnitude and its response at its training
   row. Ties follow the v13 row-major rule. Both arms also retain
   the same 42 by 17 factor array.
3. For each row, let r be the dense training-center prediction minus
   the proposal's, and let d be its factor-weighted input restricted
   to the retained local positions, including the intercept. Add
   r d / (dᵀd + 0.0001) to that row. This minimizes the squared
   center mismatch plus 0.0001 times the squared correction norm.
   Unlike an intercept-only update it can allocate the correction to
   retained slopes. It leaves all masked positions unchanged.
4. Rebalance factors and loadings. If the original unsmoothed objective
   exceeds the corresponding dense starting loss, retain that dense
   model with `accepted=0`. Check this flag before assuming the budget
   holds. The imposed factor mask concerns transformed coordinates
   within a subject and does not establish sample-specific selection
   of original acoustic measurements.

To fit just the proposed model, pass a prepared study, profile, fresh
fold cache, version, `full_only=True` and `shrink=True` for grouped days
or `shrink=False` for row interpolation to `voice15.models`.

## Read the results

The primary comparison in `summary.csv` uses `independent` selection
by validation RMSE, separately for every arm. The diagnostic `at_full`
uses the joint model's selected profile for every arm. Each delta
subtracts a specified control from the compact joint error. Strict
wins count negative deltas. The controls are the matched compact
`local`, `unshrunk` (same joint projection with s = t = 1), `v14`,
`v14_local`, `dense`, `dense_local` and the task-only `global`.
For the row protocol `unshrunk` and `full` are identical by design.
A dense local comparator can use many more loadings. All local controls
retain task factors, while their task loadings stay at zero.

NMSE omits subject ratios with test variance at most 1e−15 and keeps
all positive variances above that threshold. The number of omitted
ratios appears as `excluded`. Very small denominators can dominate
grouped-day NMSE. RMSE and MAE include every test recording.
