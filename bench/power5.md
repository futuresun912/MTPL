# Small-sample prediction and recovery of known boundaries

These checks study the MMTPL exponent in Eqs. (8) and (12). They complement the [original paired study](HALF_PAIR.md). The original paper's exact permutations are unavailable. The synthetic control below is an additional diagnostic with known coefficient jumps.

## Reproduce the paired tests

Start from the repository root. Install the [Python dependencies](TUNING.md), including scikit-learn for boundary average precision. Use a fresh results directory. For accelerated evaluation use the optional [Weber kernel](REFINEMENT.md) and [streaming graph kernel](PAIRED.md) for both protocols. The Python fallback works with both environment variables unset.

~~~sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python bench/power5_test.py
for name in SARCOS RF1
do
  python bench/half_pair.py "$name" --seed 210270 --sizes 100 200 300 500 \
    --out results/power/v4 --edges
  python bench/power5.py "$name" --out results/power/v5
done
python bench/power5_synthetic.py --out results/power/synthetic.csv
python bench/power5_audit.py results/power --synthetic
~~~

Add `--reference results/power/pr_table4.csv` to the last command for optional [reference gaps](../results/README.md). Only the audit reads the reference. The audit replays the validation decisions and recomputes summaries from the saved rows, without fitting or downloading data.

## Real-data comparison

Seeds 210270–210279 index fresh partitions of each dataset. Both protocols use the same 200 test rows, 200 validation rows, nested training prefixes, preprocessing, five-neighbor training graph and Weber prediction rule. The RF1 inputs include overlapping lag windows. These random holdouts measure interpolation. Sample sizes and repetitions from one source share observations.

Each exponent receives four fits per split, each with up to four outer iterations and two inner steps. Both powers start at the same sample coefficients. As in [the original paired study](HALF_PAIR.md), the ratio of the training fusion norms sets the actual half-power coefficient to equalize initial penalties. Every accepted step must decrease or preserve the unsmoothed target objective. An early stop does not establish convergence.

The revised protocol changes three settings together. The design choices were informed by separate development partitions using validation errors.

- SARCOS uses two regularized RBF tangent initializations. The width and kernel ridge pairs are (4, 0.01) and (8, 0.005). Kernel calculations stop after training initialization.
- RF1 uses the stabilized training secant estimates with two ridge and residual correction profiles. With c = (n / 100)² the pairs are (c, n / (n + 30)) and (4c, 1). This small-sample schedule has only been evaluated at n = 100, 200, 300 and 500.
- Both starts cross nominal fusion strengths 1/64 and 1/4. A step fraction of 1/4 damps early updates of both blocks. The preceding protocol uses 1/16 and 1 with a full step. The comparison measures a change in workflow. It cannot isolate the effect of a single update.

`v4/half_summary.csv` and `v5/half_summary.csv` report the independent validation minima and the joint-profile diagnostic. Use joint profiles for direct comparison of edge lengths at common starts. `comparison.csv` gives paired differences, sample standard deviations and strict RMSE wins relative to three controls.

1. `v4` is the preceding workflow fitted on the same split.
2. `own` scores the raw initialization of the selected fitted model.
3. `selected` chooses between the two raw starts by their own validation RMSE, independently of the trained models. The held-out test responses enter after all decisions are fixed.

The controls expose cases in which the predictive gain comes from initialization. A better score against the preceding workflow alone cannot establish that the network penalty helps.

## Synthetic boundary check

Each of 20 seeds (220270–220289) generates 500 rows, split into 100 training, 200 validation and 200 test rows. Three tasks share a uniform design on [−1, 1] × [−0.5, 0.5]. The step signal takes values −1, 0 and 1 across three equal intervals of the first coordinate. A smooth control uses √2 times the same coordinate, matching population signal variance. Task multipliers are 1, −0.8 and 1.2. Each seed reuses its design and Gaussian draws across the two signals and noise standard deviations 0.1, 0.25 and 0.5.

The initial A entries equal one. Each local intercept equals its observed training response and all other B entries are zero. Both powers start from this interpolating model. Each power independently selects the first minimum validation RMSE over five nominal strengths (0.01, 0.03, 0.1, 0.3, 1). Fusion normalization uses the training start. The solver allows 12 outer iterations with two inner steps.

The synthetic region identifiers enter diagnostics only after selection. For the step signal a positive edge links two training observations from different regions in the same task. Pool undirected local edges over tasks. Score each edge by Euclidean distance between its learned sample coefficient vectors. Average precision (AP) evaluates this ranking. The within-region and cross-region ratios divide total final length by total initial length over each edge type. High cross-region retention can coexist with high within-region variation or poor prediction. The smooth control has no region labels.

`synthetic_summary.csv` includes validation-selected test RMSE and paired differences in the `selected` rows. The five fixed-strength rows evaluate training geometry at matched penalties, with test RMSE left blank. Counts across strengths and noise levels reuse samples. They describe sensitivity rather than independent replications.
