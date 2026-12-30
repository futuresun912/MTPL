# RF1 from a common MMTPL warm predictor

This post-publication experiment asks how much a lag-aware proposal
changes RF1 interpolation and how much subsequent joint fitting adds.
It retains p = 1, the graph, training objective and geometric median
prediction rule. It uses the [v15 random splits](river15.md) with fresh
seeds 1620270 through 1620289. Each permutation reserves 200 test rows
and 200 validation rows and provides nested training sets of 300 and
500 rows per gauge. Repeated splits can reuse rows and lag histories.
These results describe interpolation. They do not test future forecasting
or the original full-data protocol.

## Training

Start from the normalized secant fit in [river15.py](river15.py).
For each center, let D hold standardized input differences to its graph
neighbors and R the corresponding differences of residuals after the
task-wide term. Divide each row of both by its original input distance
with 0.00002 added to the squared norm before taking the square root.
The proposed effective local slope matrix is

    M Dᵀ (D M Dᵀ + 0.1 I)⁻¹ R

M is a covariance over the eight lag positions, repeated separately
for each gauge. The lag covariance entry at i,j is 0.5 raised to
the absolute difference in position. Multiply its first row and first
column each by √0.5. This prefers similar slopes at neighboring lags
and downweights the first position. The positions are indices, since
the lags have unequal time spacing. One batched solve per neighborhood
size shares the same system across all outputs. Recompute each local
intercept to retain its training prediction, then factor the result
with the original task factors.

The proposal can increase the loading penalty. Balance the factors
before testing the joint move. Replacing A and B by sA and B/s leaves
predictions unchanged and gives regularization cost sU + V/s, where U
is the current factor penalty and V the proposed loading L1 plus graph
penalty. Use s = √(V/U) for positive costs. Accept the combined move
only on strict descent of the original unsmoothed target, retaining the
original pair otherwise. The proposal diagnostic precedes balancing and
the guard. The correlated lag fit only generates a candidate. It adds
no penalty to the objective.

The choice of proposal used validation data on development seeds
1603020 through 1603025. Alternatives included clipping, projected graph
steps, distance weights, different ridge strengths and lag covariances.
The evaluation uses one fixed proposal. Each fitted arm tries the two
v15 fusion coefficients, calculated from the unmodified full warm
model and response energy. Use at most three alternating iterations
per coefficient with step fraction 1/16. Select each arm independently
by validation RMSE with the weaker penalty first on ties. Test queries
are evaluated only after all choices are fixed.

## Controls

| Arm | Starting model and update |
|---|---|
| warm | Score the common v15 start directly. |
| v15 | Apply the original v15 alternating solver to the start. |
| proposal | Score the joint lag-aware proposal without further fitting. |
| local | Fold task loadings into local rows before proposing. Keep task loadings zero throughout fitting. |
| folded | Build the same proposal as joint, then fold task loadings into local rows before balancing and fitting. |
| joint | Balance and guard the full proposal, then optimize both levels. |

Folding preserves effective coefficients. All arms have access to the
same warm predictor. The local arm refits secants with no task-wide
offset, so a difference there includes the effect of the task prior.
The stricter folded comparison preserves even the proposed coefficients.
The two representations can have different scale optima and validation
choices. Compare joint with proposal to measure the incremental change
after the proposal. A gain over warm alone cannot establish that the
joint iterations helped.

## Reproduce

Use the [RF1 cache](DATASETS.md) and [Python setup](SLOPES.md) from
the repository root. Keep BLAS and native libraries fixed for replay.
Use a fresh output folder. The two sizes may run separately.

~~~sh
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
out=results/joint16
python bench/joint16.py --check
python bench/joint16.py --run 300 --out "$out"
python bench/joint16.py --run 500 --out "$out"
python bench/joint16.py --summarize --out "$out"
python bench/joint16.py --audit --out "$out"
python bench/joint16.py --replay --out "$out"
~~~

For a single full model call `joint16.train(g, val, truth, means,
controls=False)` with the RF1 training graph, validation inputs,
validation labels and training means from [half_pair.py](half_pair.py).
This skips all six control fits. The second return value is a dictionary
whose joint entry gives the selected sample coefficients.

The offline audit checks coverage, profiles, initial losses, acceptance,
monotone objective histories, validation choices and summaries. Replay
also refits the first seed of each size and compares every non-timing row.
The synthetic check covers tied designs, folded predictions, v15 parity,
direct fitting, altered test labels and corrupted logs. Process CPU time
covers initialization, all proposals, fitting and validation combined,
after one discarded warm-up per size. It excludes loading, splitting,
test scoring and file I/O. It cannot compare speed across arms.

The summary gives arithmetic means and sample standard deviations.
Differences are joint minus the indicated arm for the same seed.
A negative difference favors joint. Wins count strict decreases.
The repeated splits are dependent and small differences can change
with the data split or numerical environment.

## Observations on the 40 paired splits

| Rows | Arm | RMSE | NMSE | MAE |
|---:|---|---:|---:|---:|
| 300 | warm | 5.037097 | 0.178914 | 2.419277 |
| 300 | v15 | 5.037091 | 0.178886 | 2.419344 |
| 300 | local | 5.756414 | 0.162611 | 2.499664 |
| 300 | proposal | 5.003158 | 0.149263 | 2.390006 |
| 300 | folded | 5.003155 | 0.149261 | 2.390007 |
| 300 | joint | 5.003155 | 0.149261 | 2.390008 |
| 500 | warm | 3.554087 | 0.026186 | 1.630031 |
| 500 | v15 | 3.554129 | 0.026193 | 1.630086 |
| 500 | local | 3.865350 | 0.025960 | 1.556042 |
| 500 | proposal | 3.547134 | 0.023990 | 1.600571 |
| 500 | folded | 3.547133 | 0.023990 | 1.600571 |
| 500 | joint | 3.547134 | 0.023990 | 1.600573 |

All 80 joint trials accepted the balanced proposal. Against v15 the
joint arm lowered RMSE on 12 of 20 splits at both sizes and MAE on
15 and 17 splits. Compared with the local arm, joint lowered mean RMSE
and NMSE at both sizes. Local had the better MAE at 500 rows. The
joint and folded means differed by less than 0.000002 on all three
metrics. Scoring the proposal alone also gave nearly identical means.
The main benefit came from constructing the proposal with the task
prior. These data give little evidence for further gains from the
joint iterations.

The fields loo_min and loo_max span all mean paired differences obtained
by dropping one split in turn. They describe sensitivity, with all 20
splits retained in the reported means. At 500 rows both RMSE and NMSE
against v15 span zero in this check. Seed 1620275 contributed most of
the NMSE difference at both sizes. The median paired NMSE differences
were −0.000148 and −0.000304. A reduction in mean NMSE can therefore
overstate the gain on a typical split.
