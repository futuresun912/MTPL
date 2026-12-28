# MMTPL under a tight loading budget

This optional Python study asks when keeping a task coefficient row helps
on Parkinsons. The dense model can move a task loading into every local
row without changing predictions. Keeping that loading once can save many
local slots under a storage limit. It also changes graph and L1 penalties.

## Run

Use the [data guide](DATASETS.md) and [Python setup](SLOPES.md), with
the same numerical libraries during training and replay. Use fresh output
paths and add `--cache PATH` if needed. Start in the repository root.

~~~sh
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
out=results/v14
python bench/voice_days.py --check --out "$out/days"
python bench/audit_voice14.py --check
for version in metric residual
do
  for batch in row day stress
  do
    python bench/voice14.py "$version" "$batch" --out "$out/voice"
  done
done
python bench/audit_voice14.py --out "$out/voice" --replay
python bench/audit_voice14.py --out "$out/voice"
~~~

For parallel execution use disjoint `--offset` and `--runs` within each
batch. The first audit with replay refits the independently selected joint
models and writes per-subject errors, parameter storage and diagnostic
tables. The second verifies all tables offline with the sibling days
directory. Use `--exhaustive` on both training and audits for a separate
14-profile experiment. The default four profiles per pipeline were
frozen from mean **validation** RMSE of the v13 sparse joint model over
60 row splits. They use indices 2, 6, 10, 13 for residual and 0, 6, 8,
12 for metric. This prior screen uses the same dataset. For the day
experiment it also draws on a different split protocol. The new seeds
give paired sensitivity checks, not an untouched external sample.

## Data and controls

Use the same 16 acoustic inputs, within-subject centering, motor UPDRS
response and training-only maps as [v12](voice12.md). Age, sex and
recording time are never predictors. All 42 subjects appear in each
partition. A day means an elapsed-time bin, not a verified visit.

* Row uses seeds 1420270–1420329 and the usual 70/20/10 random split
  within subject. Most test days overlap training days.
* Day uses 1430270–1430289. Split groups of equal floor(test_time)
  separately within each subject. Allocate about 70/20/10 of groups,
  reserving at least two test groups. No day crosses a partition.
  The test can precede training. This does not measure future forecasting.
* Stress repeats 1200283 separately. Development used training and
  validation data on 1410270–1410275. Rows recur across seeds.

Every arm minimizes validation RMSE independently. The at_full policy
also evaluates all arms at the joint winner's index. Global is the prior
task-only fit. Dense and dense_local retain the v12 joint and local fits.
The v13 control uses the [previous 9N budget](voice13.md), with the same
shortlist as all new fits. Uncentered retains the original task rows
before masking. Full recomputes their slopes as task medians. Local uses
the folded start with task rows fixed at zero and retains task factors.

## Compression

1. Rank transformed coordinates separately within each subject by the
   sum of squared training contributions before masking. Zero the two
   least active slope factors out of 16, keeping the intercept.
2. For full, express each remaining task slope loading as the median of
   the effective loadings before factor multiplication. Subtract it from
   each local row. This minimizes local L1 alone at fixed loadings and
   preserves within-task edge differences before pruning.
3. Count N local intercepts and all 42 × 17 shared slots for the joint
   model against a total of 3N. Reserve no shared slots for local.
   Keep the largest remaining local slopes by absolute loading times
   the square root of absolute factor. All arms also keep the same
   factor array. The budget is global, not a per-row nonzero count.
4. Compensate each training center using the [v13](voice13.md) damped
   intercept update and rebalance. Accept only if the original objective
   does not exceed its dense value. A rejected proposal returns the dense
   fit with accepted=0. Check this flag before relying on the budget.

The effective zeros are imposed per task in transformed coordinates.
They do not imply individual selection of raw input variables. The
packed representation preserves the compressed pair exactly. It excludes
feature maps, means and training graphs. Compression can change accuracy.

For deployment pass `full_only=True, capture=out` to `voice14.models`
with an empty dictionary out, a prepared study, profile and fold cache.
Use `packed13.pack(*out['full'])` to store the pair.

## Interpreting NMSE

Test variance at or below 1e-15 makes that subject's NMSE undefined.
RMSE and MAE include all subjects. Tiny positive variances remain in
the mean of subject ratios and can dominate it. The diagnostic pooled
ratio divides the sum of test-size-weighted MSEs by the corresponding
sum of variances. It includes constant subjects in the numerator.
It is a separate diagnostic. Do not substitute it for paper NMSE.

## Optional Optuna check

Use the [v12 tuning protocol](tune12.md) on the separate five tuning
seeds. Both searches evaluate 14 profiles and reuse the first eight.
The compact option uses the new joint fit. Check accepted in the two
test files. This is separate from the four-profile comparison above.

~~~sh
for version in metric residual
do
  python bench/tune12.py "$version" --compact --out results/v14/tune
done
python bench/audit_tune12.py results/v14/tune --compact
~~~
