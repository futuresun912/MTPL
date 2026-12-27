# Matched and fresh comparisons

Run from the project root. Keep an unmodified copy of any existing results you need. The two MATLAB entry points retain their original signatures and default initializers. Both support a full model and two ablations. The settings below are optional.

## Quick checks without downloads

```matlab
run_tests
addpath('MTPL','MMTPL','bench')
mtpl_sarcos('results/mtpl_sarcos.csv')
mtpl_sarcos('results/mtpl_global.csv',false,'global')
mtpl_sarcos('results/mtpl_local.csv',false,'local')
mtpl_timing('results/mtpl_timing.csv',3)
mmtpl_support('results')
toy_holdout('MTPL')
toy_holdout('MMTPL')
```

- **MTPL.** Set `opts.init=3` for local residual ridge. For each training point, solve a Gaussian-weighted ridge correction around its task baseline. A truncated SVD projects these slopes into the existing K basis vectors. The coordinate median splits the loading into common and local contributions before the original alternating updates. The two additional options are `localWindow` (neighbor count including self, plus distance ties) and `localRidge`. These affect initialization only. The training graph and Weber prediction still use five neighbors in the demo. Cached feature moments have a size limit. Set `keepStart=true` to inspect the starting parameters.
- **Fixed SARCOS split.** Each task has 600 training, 200 validation and 200 test rows. The demo selects by validation RMSE before opening the test set. It then refits on 800 rows and scores the selected model and the previous linear reference. It also scores queries with no identical fit input. The local and global ablations run their own searches. Global-only omits duplicate candidates that differ only in unused local options. The timer includes initialization and fitting at the two specified budgets, excluding search, graph construction and prediction. Iteration counts differ.
- **MMTPL.** Set `opts.cliqueMoves=true` for tied local cliques with the full p=1 model and positive fusion penalty. This option pools updates only on complete connected components without cross-level edges. A local subgradient capacity check can release tied updates. It gives no global optimality guarantee. Custom starts use `initialA` and `initialB` together. With graph initialization, the local-only mode absorbs the task-wide coefficient into the local vectors so that it can start with the full model's predictions.
- **Support study.** The journal toy study holds out 20% of the graph vertices per task. Only training labels enter fitting. A one-standard-error rule chooses the strongest eligible loading penalty and then the lowest validation error. The graph contains group information. Exact support is scored after refitting. The two solvers are compared at common selected penalties, with the released parameters as a separate control.
- **Toy prediction.** Five partitions with seeds 62000–62004 retain 80% of each task for fitting. The released penalties are fixed. All three modes are evaluated on the remaining vertices using the supplied edges to training nodes, with an outer limit of 40. This experiment assumes the test-to-training links are available.

## Repeated real-data evaluation

Install the [Python dependencies and optional Weber kernel](README.md) and make Octave available. For an optional second native kernel on Linux, compile from the repository root.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
c++ -std=c++17 -O3 -fPIC -shared bench/weber.cpp -o weber.so
c++ -std=c++17 -O3 -ffp-contract=off -fPIC -shared bench/large_step.cpp -o step.so
export MTPL_WEBER_LIB="$PWD/weber.so" MTPL_LARGE_LIB="$PWD/step.so"
python bench/test_models.py
python bench/test_refine.py
python bench/large_verify.py --cache .cache
python bench/run_refined.py --cache .cache --octave octave-cli
```

Omit the compiler commands, library exports and `large_verify.py` to use NumPy and SciPy alone. The optional MMTPL kernel operates on the shared design in `large.py`. It computes the same ordered-pair objective and block steps. The verification command compares both backends on the same input for both validation candidates. It measures median CPU fit time with a warm-up and alternating order.

For separate stages use `--part small`, `--part large` and `--part matlab`, then `--part audit`. A full run produces per-seed records under `results/refinement`. The audit checks seed coverage, validation selection and objective descent, then rebuilds the following tables with no published numbers required.

| File | Interpretation |
|---|---|
| summary.csv | Main errors per metric and method. Two separate sets of ten splits, with sample standard deviations. |
| ablations.csv | Mean RMSE, paired differences, their standard deviations and strict win counts for full versus global, local and starting predictors. |
| paired.csv | Same PR partitions and short grids for both algorithms, including identical caps. Differences are MMTPL minus MTPL. |

The first cohort reuses seeds 30270–30279. The second uses seeds 60270–60279. The underlying data are the same, so the second cohort tests partition sensitivity. Training, validation and testing fractions are 60/20/20 for MTPL with refitting and 70/20/10 for MMTPL without refitting. See [dataset handling](DATASETS.md) for ambiguous targets, task grouping and duplicate records. Undefined task NMSEs are counted. Inspect exclusions before making comparisons.

### Which implementation produced each number?

- **Primary MTPL SARCOS** invokes `Least_MTPL` in Octave via `mtpl_repeat.py`. Each split compares two initialization windows on validation rows. The regularizer, K, short update schedule and window candidates are fixed in advance. This uses the released 1,000 rows per task. The supplementary Python tangent-start results have a separate file.
- **Primary MMTPL SARCOS and RF1** use `large.py` on the full shared inputs. SARCOS also reports errors after excluding any test input that occurs in the training or validation design. RF1 clips each feature at its training 0.2% and 99.8% quantiles and restores unit scale. Target values and test membership are unchanged. To compare RF1 with standard preprocessing, rerun `large.py RF1 --tree` with the desired seed and a different output directory. Random RF1 and Sales splits do not measure future forecasting performance.
- **Remaining primary runs** use the Python implementation of the objectives. The short validation grid in `refine.py` includes the initial estimates and proximal step fraction. School, Sales, Computer and Parkinsons use a training-only empirical Bayes initializer with pooled or partially pooled residual variance. The intercept includes the training response mean. Housing and WQ use ridge starts. Primary Isolet retains the 100 PCA coordinates. A supervised within-class metric on these coordinates uses training letter codes only and is reported separately.
- **Ablations and matched comparison** use the batched Python implementation. Each model and each ablation select by their own validation RMSE. Full and local-only have equal predictions at the same start. SARCOS and RF1 in the PR comparison are capped at 2,000 rows per task. Isolet ablations use the supervised metric. SARCOS ablations use an auxiliary RBF regression on training residuals to initialize local slopes, keeping the original dimension for the subsequent network Lasso and Weber prediction. The raw RBF predictor is also scored. The initial model can outperform the fitted model. Report these controls alongside downstream errors.

To inspect just validation scores or run a single study, use for example

```sh
python bench/refine.py MTPL Computer --validation-only --repeats 1
python bench/refine.py MMTPL WQ --out results/example
python bench/mtpl_repeat.py --seeds 60270 --repeats 1 --out results/example/one.csv
```

## Small-sample exponent comparison

```sh
python bench/mmtpl_half.py --start 51500 --out results/control.csv
python bench/mmtpl_half.py --start 51500 --adaptive --out results/adaptive.csv
```

Both runs use seeds 61000–61009 with 100, 200, 300 and 500 training observations, 200 validation and 200 test rows. The control retains the previous two configurations per exponent. The adaptive run uses leave-one-out ridge initialization per response and matches the two graph penalties at a common starting point. It tests three configurations per exponent and uses the same iteration cap for both p values. Compare p values within a run. Comparisons between runs also reflect the change in search budget. See the [experiment guide](README.md) for the original seven-size protocol.
