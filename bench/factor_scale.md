# Post-fit factor scaling at fixed predictions

This optional diagnostic for the [batched solvers](fast_models.py) checks how
much of the objective can be reduced by changing the factor representation
alone. It preserves every fitted sample coefficient. Consequently the Weber
rule has the same inputs up to roundoff. It can change the separate task and
local terms, their norms and their counts of exactly zero entries. It supplies
no evidence about improved test error or feature selection.

## Usage

For an existing training graph `g` and solver configuration `p`, keep the final
factors explicitly and pass them to [factor_scale.py](factor_scale.py).

~~~python
from fast_models import fit
from factor_scale import equilibrate

info = {}
theta, history = fit(g, p, diagnostics=info, keep_factors=True)
a, b = equilibrate(g, p, info['pair'])
~~~

Use the same `part='local'` or `part='global'` in both calls for a restricted
fit. Only the full model permits the translation below. The scale step
supports both methods with the ordinary fusion norm (exponent 1). Set
`center=False` to omit translation. The routine works on copies and rejects
an incompatible restriction. It falls back to the input factors if the
computed objective increases or the returned sample coefficients fail the
numerical comparison.

## Two steps

1. Add a vector to the task loading and subtract it from the local loadings.
   This preserves every task-plus-local sum. MTPL has separate local graphs,
   so a different vector can be used for each task. MMTPL has additional
   task-to-task edges, so it uses a single vector across all tasks. Every edge
   difference is unchanged. The L1 penalty is minimized over this family by
   the coordinate medians of the negated task loadings and positive local
   loadings. Ties use the point in the median interval closest to zero.
2. Multiply each factor column by a positive scalar and divide the matching
   loading column by the same scalar. In MTPL a column indexes a latent
   dimension. In MMTPL it indexes a feature. The inverse scaling preserves the
   product. The factor penalty scales with power `h=2` for the squared MTPL
   basis norms and `h=1` for the MMTPL group norms.

Let `u_j` and `v_j` denote the current weighted factor and L1 costs for
column j. Let `q_j` sum the squared column differences over edges, each
multiplied by the edge weight and fusion penalty and divided by that edge's
current Euclidean length. A zero-length edge stays at zero and contributes
nothing. The square-root tangent inequality applied to squared edge lengths
bounds the fusion cost at scales `c_j` by

~~~text
0.5 * sum_j q_j * (1 + c_j^(-2)).
~~~

This bound is tight when all scales equal one. Including the other two
penalties gives a separable upper bound. Its positive minimizing scale solves
`h u_j c_j^(h+2) = v_j c_j + q_j`. The routine bisects this equation,
leaving the scale at one if either side has zero cost. A single update
minimizes the bound on active columns. It does not certify joint optimality
of the original model.

## Reproduce the training audit

Run from the repository root with [Python dependencies](TUNING.md). For the
accelerated configuration enable [the optional libraries](fast_factor.md).
The check and log audit are offline. The run takes `--cache PATH` for a
prepared [data cache](DATASETS.md). Use an empty output directory.

~~~sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python bench/scale_check.py --check
python bench/scale_check.py --run --out results/scale
python bench/scale_check.py --audit --out results/scale
~~~

For each method and dataset, the run fits the first and last of the 14
[fixed profiles](CONTROLLED.md) on seeds 620270 through 620279. Only training
rows enter fitting and evaluation. The experiment uses 60% for MTPL and 70%
for MMTPL, without validation selection or refitting. The two profiles for
a seed use the same training rows.

`fits.csv` stores the exact objective and unweighted loading L1 before
translation, after translation alone and after both steps. The final L1
can increase even if the objective decreases. Exact zeros count all task
and local loading entries, excluding the factor matrix. `max_theta` and
`max_prediction` compare sample coefficients and training predictions.
`summary.csv` reports averages of per-fit percentage drops, average zero
percentages and maximum discrepancies. Timing reports median single-thread
process CPU milliseconds for the fit and for the extra checked update
separately, excluding graph construction, initial factors and external
audit calculations. These timings describe the incremental cost on one
machine. Repeated runs can vary.

The offline audit validates coverage, training sizes, objective descent,
translation L1, numerical differences and timing fields. It checks the
existing summary or regenerates it from the fit records if missing.
