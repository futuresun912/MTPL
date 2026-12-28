# Robust starts and tests of the global component

The two [MTPL and MMTPL objectives](../README.md) have separate solvers. The experiments here retain their graph, loss and Weber prediction rule. They examine how training-only initial coefficients, the input representation and a limited optimization budget affect generalization. The examples require Python 3.10+, NumPy, SciPy and Optuna. The optional synthetic control uses scikit-learn.

| Method | Experiment | Reproduction guide |
|---|---|---|
| MTPL | Seven random coefficients at initialization, all coordinates free during optimization | [School](school5.md) |
| MMTPL | Robust task prior and factor balancing | [Computer](computer5.md) |
| MMTPL | Water quality and voice measurements | WQ and Parkinsons below |
| MMTPL | Two powers, validation-selected starting models and known group boundaries | [SARCOS, RF1 and synthetic controls](power5.md) |

## WQ and Parkinsons

Each batch comprises ten random partitions with the [same data conventions](DATASETS.md) as the [earlier ablation](PAIRED.md). The first three batches reuse the earlier splits. The last batch uses new permutations of the same data. Neither paper's exact random splits are available. Use a fresh directory for each experiment. The default controls keep 70% training, 20% validation and 10% testing.

All three variants use the same training arrays, eight fixed candidates and six seeded Optuna TPE trials per variant. Each level selects its own earliest minimum validation score, so the last six proposals can differ. The full and local-only initial sample predictors agree at the same settings. The global-only model omits the initial residual corrections. Fits allow three outer iterations with two inner updates and must have a nonincreasing original objective. This short search is sensitive to initialization.

### WQ

The four abundance levels are 0, 1, 3 and 5. Apply a square root to each before fitting training means and scales. A separate sensitivity run can skip this step with `--raw`. That option has its own filenames and is outside the default comparison.

For all 16 responses, blend ridge slopes with four rounds of Huber reweighting. Each round uses a per-task cutoff of 1.5 times the median absolute residual with a floor of 0.01. Cap the residual used to initialize local intercepts at three or six times its median absolute value. One Gaussian kernel factorization is shared over all targets and starts. Its kernel is exp(−squared distance / 28) with ridge 0.35. The training correction is K(K + 0.35 I)⁻¹r. The profile fields are ridge, robust fraction and residual cap. Training of the MMTPL factors and scoring use the unmodified responses.

Use validation RMSE + 0.7 MAE + 0.25 s NMSE with s equal to the median training response standard deviation over tasks. This score reduces the dependence on squared errors in a few skewed outputs. Only the score used to select the model changes. Each metric is reported separately. The v4 control used validation RMSE, so the comparison combines a change of initialization, feature scaling and selection. Development used validation observations on seeds 310010–310016.

### Parkinsons

Use the original 16 positive voice measures. Compute their logarithms and standardize within subjects using training statistics. Partially whiten pooled training rows with the symmetric inverse fourth root of the second-moment matrix plus 0.01 I, then rescale to unit pooled standard deviation. No voice ratios or time stamps are added. The change of coordinates affects graph construction and the meaning of feature sparsity.

For each subject, initialize ridge coefficients with strength 32 or 128 and an unpenalized intercept. Shift the intercept by zero or one quarter of the training residual median. Initialize local intercepts with half the smoothed training residual, using exp(−squared distance / 32) and ridge 0.25. Apply the scalar [factor balance](PAIRED.md) separately after each restriction. Select by validation RMSE. Development used validation observations on seeds 320010–320019.

Neither study evaluates a kernel at prediction time. The reported pre-fit values use the initial coefficients for each selected model. They are conditional controls. The [power experiment](power5.md) also selects an independent initialization-only control.

### Commands

Run from the repository root. If reusing the previous logs, copy the original non-ratio files and matching trial histories to the relevant v4 directories and omit the corresponding baseline commands.

~~~sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python bench/test_robust.py
for seed in 60270 70270 100270 150270
do
    python bench/paired_levels.py WQ --seed "$seed" --out results/water/v4
    python bench/paired_levels.py Parkinsons --seed "$seed" --out results/voice/v4
    python bench/water.py --seed "$seed"
    python bench/voice.py --seed "$seed"
done
python bench/robust_checks.py WQ results/water
python bench/robust_checks.py Parkinsons results/voice
~~~

The audit writes comparison.csv. A negative delta favors the current full model. The reference rows combine the first 30 splits and the all rows cover all 40. Repeated partitions share observations. Strict win counts and sample standard deviations are descriptive. Tiny differences need confirmation in other data.

### Supplementary refit

These commands read only validation histories to select hyperparameters. Refit the selected models from scratch on the combined training and validation samples with no new search, then score the original test fold. This uses 90% for fitting, so report these results separately from the main experiment. The refit comparison uses the 70% fit and both refitted ablations as controls.

~~~sh
python bench/robust_checks.py WQ results/water --mode refit
python bench/robust_checks.py WQ results/water --mode audit-refit
python bench/robust_checks.py Parkinsons results/voice --mode refit
python bench/robust_checks.py Parkinsons results/voice --mode audit-refit
~~~

## Optional fused CPU updates for both methods

Build both shared objects with a C++17 compiler on Linux. The second library consumes the first library's streamed graph. With MTPL_PROX_LIB unset, streamed graphs use the previous coefficient update. With both variables unset the solver uses NumPy and SciPy. These flags apply to fast_models.py. The separate shared-design backend for full-size RF1 and SARCOS has its own [build steps](REFINEMENT.md).

~~~sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
c++ -std=c++17 -O3 -ffp-contract=off -fPIC -shared bench/edge_ops.cpp -o edges.so
c++ -std=c++17 -O3 -ffp-contract=off -fPIC -shared bench/proximal.cpp -o prox.so
export MTPL_EDGE_LIB="$PWD/edges.so" MTPL_PROX_LIB="$PWD/prox.so"
python bench/check_proximal.py --out results/proximal.csv
~~~

The new kernel accumulates the diagonal bound, residual gradient, graph gradient and soft threshold using one step array and one gradient buffer. The outer loop, smoothing, factor solve, objective check and retries are identical. The timing control always uses the streamed edge kernel. After one warm-up pair it alternates order for seven pairs of fits on the same split and initial factors. Each pair checks the full parameter matrix and objective trajectory at relative tolerance 1e-9 and absolute tolerance 1e-10. The medians measure CPU time spent fitting. They exclude preprocessing, graph setup, selection and prediction.
