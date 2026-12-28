# Paired prediction and decomposition checks

Use the [data conventions](DATASETS.md) and [Python dependencies](TUNING.md). The MATLAB examples and the short, batched Python experiments use separate solvers. The scripts below keep the MMTPL objective, factor dimensions and Weber prediction rule. They vary the initialization, training-only preprocessing and search. The iteration caps make these sensitivity experiments. Exact paper splits are unavailable.

| Question | Procedure |
|---|---|
| How does MTPL behave on many short tasks? | [Partial pooling and training lag moments](MT_SEARCH.md) |
| Can MMTPL learn from RF1 without propagating extreme slopes? | [Guarded RF1 and a paired local control](RF_GUARD.md) |
| How does the graph exponent affect model grouping and test error? | [Matched p = 1 and p = 1/2 runs](HALF_PAIR.md) |
| Does the task-wide coefficient help with a fixed search budget? | The three-level and scalar-balance studies below |

## Journal Fig. 5 datasets

Run from the repository root. Use fresh output folders. Keep the split seed identical for all variants. The first two groups of ten splits can reuse the corresponding earlier tuning logs. Each group contains different random partitions of the same underlying data.

~~~sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python bench/test_levels.py
for name in Computer Parkinsons WQ
do
  for seed in 60270 70270 100270
  do
    python bench/tune.py MMTPL "$name" --seed "$seed" --extra 6 --out results/levels/baseline
    python bench/paired_levels.py "$name" --seed "$seed"
  done
done
python bench/audit_levels.py results/levels
~~~

The split is 70% training, 20% validation and 10% test. Fit on training only. WQ shares the row permutation across targets. On Computer, there are only two test scores per student. Tasks with identical test scores are excluded from NMSE only. The audit checks counts. A task-specific training mean is added back in every mode.

Each level gets eight fixed configurations and six Optuna TPE proposals. The candidate sets, sampler seeds and budgets match. Validation trajectories can differ. Each level selects the first minimum validation RMSE before any test scoring. The three modes share graph construction and cached training statistics. The joint search time includes all three modes. Never infer separate speedups from per-trial times in this cache.

- Computer uses empirical Bayes slopes with optional partial pooling of the spread of each student's scores. In the log, strength is the spread shrinkage, with zero for plain empirical Bayes. Noise is the pseudo-observation count.
- Parkinsons uses training midranks within each subject, ridge slopes and a partial median adjustment of the intercept. Strength is the ridge coefficient and noise is the fraction of this adjustment. For a separate feature sensitivity study, pass `--ratios` to replace two redundant columns with jitter and shimmer ratios. Audit that variant with `--ratios` and the corresponding seeds.
- WQ uses one ridge and one Gaussian kernel factorization shared across output columns to smooth the training residuals. Strength and noise are the ridge and kernel regularizers. The residual correction enters the bias coordinate of the local coefficients. The predictor has no kernel evaluation at inference.
- For each non-bias feature, initialize the global beta at the square root of the mean absolute slope, with a floor of 0.1. Put the signed, scaled slopes in A. This removes initial disagreement on these global beta coordinates. The intercept keeps a nonzero factor even for a zero task bias. The residual fraction controls the local intercept correction.
- In the local-only variant, add each global beta to all its local betas and set its global beta to zero. This gives the same starting sample predictors as the full model. Freeze that zero block in the solver. The global-only variant freezes all local entries at zero. Each fit allows three outer steps and two inner steps. The raw starting predictor at the validation winner is reported as a control.

## Factor balance with a fixed grid

The full and local-only models can represent the same starting predictors. Their penalties differ because the local-only representation duplicates the task-wide coefficient. After imposing each restriction, let U be the weighted penalty on A and V the sum of weighted penalties on B. The mapping (A, B) to (c A, B/c) preserves predictions. For positive U and V the optimal scalar is sqrt(V/U), minimizing c U + V/c. Keep the original scale when either cost is zero. The MATLAB implementation already supports balancing between iterations. This study isolates balancing at **initialization** in the Python solver.

~~~sh
for seed in 120270 130270 140270
do
  for name in Computer Parkinsons WQ
  do
    python bench/balance_check.py "$name" --seed "$seed"
  done
done
python bench/audit_levels.py results/balance --balance --seeds 120270 130270 140270
~~~

Compare both scales and both levels at the same four fixed profiles, with independent validation. These runs have a smaller budget and different seeds from the Optuna experiment. Assess their paired differences separately. A lower initial training objective need not imply lower test error. The audit writes paired means, sample standard deviations, strict wins and excluded task counts to comparison.csv. Negative differences favor the full model.

## Optional acceleration of both batched solvers

Use a C++17 compiler on Linux. Leave MTPL_EDGE_LIB unset for the NumPy and SciPy reference. To reproduce the microbenchmark, use a single BLAS thread.

~~~sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
c++ -std=c++17 -O3 -ffp-contract=off -fPIC -shared bench/edge_ops.cpp -o edges.so
export MTPL_EDGE_LIB="$PWD/edges.so"
python bench/check_edges.py
python bench/test_tuning.py
python bench/test_half_pair.py
~~~

The extension streams undirected edges for coefficient distances and Laplacian products. It avoids intermediate edge-by-feature difference arrays and repeated CSR construction. The Python code still computes both objective penalties, the half-power normalization and acceptance decisions. This option affects Graph in fast_models.py. Full RF1 and SARCOS use the separate [shared-design backend](REFINEMENT.md).

The timing check runs one warm-up and seven alternating pairs per configuration. It verifies fitted parameters and objective trajectories against the reference at relative tolerance 1e-9 and absolute tolerance 1e-10. Times are median process CPU seconds for fitting only. Graph construction, initialization, validation search and prediction are excluded. The penalties are timing controls, independent of the data-specific prediction studies.
