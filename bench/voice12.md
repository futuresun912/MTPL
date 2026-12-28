# MMTPL training-graph update and repeated scores

This optional extension of [the v11 experiment](voice11.md) asks whether
residuals between neighbors and repeated training scores can improve
the existing within-subject interpolation model. It also measures the
effect of allowing free task rows during refinement.

## Reproduce

Use the data and optional builds in [SLOPES.md](SLOPES.md) and a fresh
output directory. Append `--cache PATH` to training and replay commands
to use a prepared cache.

~~~sh
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
out=results/voice12
python bench/test_voice12.py
for version in residual metric
do
  python bench/voice12.py "$version" --out "$out"
  python bench/voice12.py "$version" --out "$out" --stress
done
python bench/audit_voice12.py "$out" --replay
python bench/audit_voice12.py "$out"
~~~

The default experiment uses three batches of 20 starting at 1290270,
1300270 and 1310270. For parallel execution, pass one of these seeds
with `--bases` at training and `--base` at replay. Run the stress replay
separately with `--base 1200283` and run the last audit without a base.
A training run with `--validation-only` omits test scoring. Development
used only training and validation outcomes on 122xxxx seeds. Across
different random splits individual observations can recur.

The previously identified high-NMSE split 1200283 is retrospective.
The `stress` rows stay separate from `fresh` in all summaries. The
[variance diagnostic](variance12.md) studies how often small denominators
arise under random splitting and has no role in the fitting code.

## Protocol

Each pipeline uses 16 acoustic inputs plus an intercept, the original
motor score, training-only scaling and the [v11 coordinates](voice11.md).
Each split has 4,111 training, 1,174 validation and 590 test rows,
with every subject appearing in all three sets. Scores estimate
interpolation within the same 42 subjects. Neither future visits nor
new subjects are evaluated.

Each arm selects the earliest minimum validation RMSE over the same
14 profiles. The primary comparison is `independent`. The diagnostic
`at_full` uses the joint winner's index for every arm.

| Arm | Role |
|---|---|
| v11, v11_local | Previous joint and local refinements |
| global | Previous task-only comparator |
| no_stabilization | New joint fit including balancing and the graph update, with the repeated-score correction disabled |
| local | New fit with task loadings folded into local loadings before refinement and fixed at zero |
| full | New joint fit with free task loadings |

The two new fits start from the same effective predictor and use the same
training information and update rules. The local fit retains task factors
and the common pilot. Balancing and subsequent numerical directions depend
on each representation. The global comparator has no local graph update.

## Optimization

1. Start from the accepted mixed v11 residual proposal. Let A and B be
   the weighted factor and loading penalties, with graph fusion included
   in B. For fixed predictions their total after scalar rescaling is
   Ac+B/c. Take a half step in log scale to the minimizer, multiplying
   the factors by (B/A)^(1/4) and dividing the loadings by that value.
   Use unit scale if a penalty vanishes. Each representation checks its
   own unsmoothed objective.
2. Retain the v11 alternating steps and interpolation adjustment. Let W
   be the normalized training adjacency on local nodes, X the design and
   Θ the provisional effective coefficients. Compute the neighbor residual
   eᵢ = yᵢ − xᵢᵀ(WΘ)ᵢ in centered score units. Use Wᵀ diag(e) X to form
   a local direction. Remove each row's component along xᵢ and divide by
   its weighted incoming sum of squared design norms, floored at 0.5.
3. Convert to loadings with the factor multiplier a/(a²+0.00025).
   Project again, now perpendicular to xᵢ ⊙ a, and multiply by 3/4.
   Only this projected component preserves the fitted value at the
   training center. The arithmetic neighbor average constructs a training
   direction. Prediction still uses the weighted geometric median.
4. Let q be the frequency of the most common centered training score c
   within a subject. Define t = clip(4(q−3/8), 0, 1). For each effective
   loading w, add −3tw/64 and add tc·a₀/(8(a₀²+0.00001)) to the intercept
   loading, with a₀ the associated factor. This is a damped intercept
   offset plus slope shrinkage. It can overshoot the mode and uses no
   query labels or test variances.
5. The alternating fit and corrections constitute one proposal. Test
   correction fractions 1, 1/2, 1/4 and 1/8 against the balanced
   **pre-alternation** objective. Retain the alternating fit if all fail.
   A corrected fit may exceed the intermediate alternating objective.

## Interpreting the files

`summary.csv` reports joint minus comparator, strict wins and simultaneous
wins against both local and global. NMSE keeps the existing weighting
by subject test size and omits undefined ratios when variance is at most
1e−15. RMSE and MAE keep every row. No high-error splits are removed.

Replay refits all six arms **only at the joint winner's profile** and
checks validation, diagnostics and test scores. It writes per-subject
rows for four arms (v11, no_stabilization, local and full). The offline
audit reconstructs their three errors and verifies matching labels'
variances, training concentration weights and coverage across arms.
`diagnostics.csv` includes the ratio of test-size-weighted sums of MSE
and variance, the largest single contribution to NMSE and the equally
weighted mean MAE over subjects with positive t. The pooled ratio is
a supplementary diagnostic and differs from the paper's NMSE.

For runs without controls and optional Optuna search see [tune12.md](tune12.md).
