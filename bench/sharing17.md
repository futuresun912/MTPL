# Computer ratings with task sharing and a matched continuation

[sharing17.py](sharing17.py) adds an optional continuation to the
[four-fold Computer estimator](ratings12.md). It supports both paper
factorizations. For MMTPL it also measures the contribution of the
task graph separately from that of free task loadings.

## Which path to use

For a short additional fit, keep the original calibration and use
`adaptive=False`. This skips the extra peer features and graph search.
For the cross-fitted sharing study use `adaptive=True`. With
`controls=False` both variants return just the joint model. From the
repository root with the [data cache](DATASETS.md) ready, run

~~~sh
PYTHONPATH=bench python -P - <<'PY'
from sharing17 import load, partition, train, queries, evaluate
raw = load('Computer', '.cache')
for method in ('MTPL', 'MMTPL'):
    x, y = partition(*raw, 'Computer', method, 1750270)
    fold, states, log = train(method, x[0], y[0], x[1], y[1],
                              controls=False, adaptive=False)
    q = queries(fold.g, x[2])
    print(method, evaluate(fold.study, states['joint'], q, y[2]))
PY
~~~

This example expects repeated designs, one rating per student per design
and enough coverage for every design to occur in the remaining training
rows of each inner fold. Computer contains 190 students and 20 designs.
The example uses Python 3.11 or later for the -P flag.

## Protocol

Freeze the winning validation profile from the same fourteen v16
candidates for all arms. MTPL trains on 60%, validates on 20% and refits
on their union. MMTPL uses 70% for training and 20% for validation, with
no refit. The corresponding test fractions are 20% and 10%. The two
methods have different test sizes. Compare arms within a method.

The extended calibration reuses the four fixed-profile masked fits.
Standardize each student's remaining ratings by subtracting their mean
and dividing by the square root of their population variance plus 0.5.
Similarity between two students is the dot product of their standardized
scores on designs rated by both, divided by the product of their two
overlap norms, adding 2 to each squared norm before taking its square
root. Use softmax-weighted averages over other students who rated the
missing design, with inverse temperatures 0, 4 and 12. Also interact
these three averages with the student's scale minus 2.

Add these six features to the existing 25 calibration terms and refit
the same ridge regression to the masked residuals. The coefficients,
including those on the three sharing scales, are learned from training
rows. Apply the difference between the new and old predicted residual
directions with multiplier 0.5. As in v16, guard the combined
correction against the objective at the pre-fit start. This step can
increase loss relative to the intermediate v16 predictor.

For MMTPL only, try multiplying **only task-task** edges by 0, 1, 16 or
256 in the continuation. Evaluate all four on each fixed-profile masked
fit before calibration. Select the lowest mean of the four fold RMSEs
with the smaller multiplier first on a tie. This adds 16 short solves.
Apply the selected multiplier solely to the final continuation. The
v16 initialization and earlier fits retain their original task graph
in all arms, including the zero-edge control.

Both methods allow up to two more alternating iterations after calibration.
The rate is 1/16 for MTPL and 1/4 for MMTPL. Accept only nonincreasing
original loss within each continuation. Changing the multiplier or
folding the task rows changes the penalty. Compare objective values
within each arm at fixed penalties. The development phase used
training and validation rows of seeds 1700000–1700005.

| Arm | Interpretation |
|---|---|
| v16 | Original validation winner, including the MTPL refit |
| refined | Continue v16 without the peer calibration, with the selected multiplier for MMTPL |
| shared | Extended calibration before continuation |
| local | Fold the task loadings into every local row of shared, freeze task loadings at zero, continue |
| joint | Continue shared with both levels free |
| no_edges | MMTPL joint with zero task-edge weight in the continuation |
| unit | MMTPL joint with the original task weights in the continuation |

The local and joint arms have exactly the same effective coefficients
at entry. Both retain the task factors and the same information from
the preceding fits. Their difference tests only the last continuation.
The no_edges and unit controls isolate the last task graph update.

## Results and limitations

Twenty random splits use seeds 1710270 through 1710289. Two further
rotations start at 1711270 and 1712270. Each rotation holds out each
student's ratings exactly once over five MTPL or ten MMTPL folds.
Aggregate all 20 predictions per student before scoring a rotation.

| Method | Random arm | RMSE | NMSE | MAE |
|---|---|---:|---:|---:|
| MTPL | v16 | 1.569307 | 1.183617 | 1.318690 |
| MTPL | local | 1.568296 | 1.186297 | 1.317479 |
| MTPL | joint | 1.568033 | 1.188982 | 1.316913 |
| MMTPL | v16 | 1.456830 | 1.782063 | 1.304219 |
| MMTPL | refined | 1.453917 | 1.786658 | 1.301406 |
| MMTPL | local | 1.455874 | 1.785585 | 1.303157 |
| MMTPL | joint | 1.454391 | 1.786591 | 1.301715 |
| MMTPL | no_edges | 1.454256 | 1.785526 | 1.301621 |
| MMTPL | unit | 1.454252 | 1.785537 | 1.301618 |

MMTPL joint improved RMSE over the matching local control on 19 of
20 splits. The absolute gain was small. The continuation without peer
features had even lower mean RMSE. The task-edge multiplier was zero
on 10 splits, 16 on two and 256 on eight. Adapting it gave no clear
advantage. On complete rotations MMTPL mean RMSE was 1.65828 for v16,
1.65765 for local and 1.65604 for joint. The corresponding MTPL values
were 1.66882, 1.66754 and 1.66714.

After inspecting these results we evaluated the shorter fixed path
on seeds 1750270 through 1750289. It keeps the v16 start and the
original penalties, skipping both new searches. Its local control folds
that same v16 start. MMTPL mean RMSE was 1.460415 for v16, 1.459269
for local and 1.457829 for joint, with 17 joint wins over local.
The no_edges control scored 1.457828. The gains point to updating
task loadings along with local rows. The final task-edge penalty has
little independent effect here.

On both random batches, mean NMSE increased for both methods versus
v16. Two test ratings can have tiny or zero variance. Only the NMSE
term omits variances at most 1e-15. The pooled ratio uses all task
MSEs and all task variances. Repeated splits reuse observations.
Wins and paired differences are descriptive.

## Reproduce

Use a fresh directory, [native libraries](speed17.md) and the optional
[posterior library](ratings15.md). Preserve the same environment
for exact replay. The offline audit needs only the CSVs and Python
dependencies. Replay refits the first split in each random batch and
the first fold of each rotation.

~~~sh
out=results/sharing17
python bench/sharing17.py --check
for flag in "" --fixed
do
    for method in MTPL MMTPL
    do
        python bench/sharing17.py --run "$method" $flag --out "$out"
    done
    for mode in --summarize --audit --replay
    do
        python bench/sharing17.py "$mode" $flag --out "$out"
    done
done
~~~

Trials include profile scores, fold-major coupling scores, peer
coefficients and loss traces. Test tables include variance coverage.
The rotation task tables permit reconstruction of full-catalogue
metrics. Summaries use joint minus the named arm. Negative differences
favor joint. Use the fixed subdirectory for the shorter follow-up.
