# Warm starts and Optuna

Both [MTPL](../MTPL/) and [MMTPL](../MMTPL/) keep their original objectives, signatures and default initialization. There are three ways to run a study.

| Goal | Entry point | What it fits |
|---|---|---|
| Tune the MATLAB code on your own graph or the supplied toy data | [tune_octave.py](tune_octave.py) | The MATLAB solvers through GNU Octave, with model export |
| Run repeated holdouts and ablations | [tune.py](tune.py) | The batched Python implementations, including the short SARCOS tangent-start experiment |
| Use the full PR SARCOS or RF1 design | [tune_large.py](tune_large.py) | MMTPL with shared input rows and optional C++ kernels |

## MATLAB and GNU Octave

A warm-up iteration alternates the two parameter blocks at lower penalties. With two steps, the multipliers are 0.1 and the square root of 0.1. The solver scores the initial factors and both candidates with the requested **final** penalties. The earliest minimum starts the regular solve. A lower training objective need not give a lower prediction error. Keep zero steps in any validation search.

```matlab
addpath('MTPL','MMTPL','bench')
opts = struct('warmSteps',2,'warmFraction',0.1);
% MTPL requires one local graph per task and the basis dimension K.
[theta,s] = Least_MTPL(X,Y,S,lambda1,lambda2,lambda3,K,opts);
% MMTPL requires the joint graph R with a global node before each task.
[theta2,s2] = Least_MMTPL(X,Y,R,lambdaA,lambdaGraph,lambdaB,opts);
```

`warmSteps` defaults to 0. `s.warmFval` includes step zero and `s.warmBestStep` is zero-based. `s.Fval` begins after selection. `s.time` includes `s.warmTime`. The main iteration limit and `s.nIter` exclude warm-up steps. To reproduce the paired checks, run `run_tests`, then `toy_holdout('MTPL','results/mt.csv',5,[0 2])` and the corresponding MMTPL command with a different filename. The supplied graph encodes groups and includes links from query vertices to fit vertices.

## Tune the MATLAB solvers

Install Python 3.10 or later and make `octave-cli` available, or pass its path with `--octave`. The MATLAB functions themselves need no Python installation. The tuning scripts were tested with Optuna 5.1.0. Run from the repository root.

```sh
python -m pip install numpy scipy scikit-learn optuna
python bench/tune_octave.py MTPL --trials 8 --warm-steps 2 --seed 62000
python bench/tune_octave.py MMTPL --trials 8 --warm-steps 2 --seed 62000
```

The examples use the released synthetic graphs. Each task has a fixed 20% outer test split. Inside the remaining 80%, the last two stages are selection on a 20% validation subset and refitting on all 80%. Use seeds 62000 through 62004 for the five paired comparisons. Trial zero uses the reference penalties. Trial one uses the same penalties with the maximum warm-up length when enabled. The sampler searches for three penalties on log scales within a factor of 64 of their reference values and from zero to the chosen maximum warm-up length. Selection minimizes validation RMSE. Every trial may take up to 40 main iterations by default. Refit times and search times are separate.

For a custom split, save a MATLAB v7 file with these fields. Do all preprocessing and graph fitting using the training partition only.

| Field | Contents |
|---|---|
| X, Y | Cell arrays with feature-by-sample matrices and matching responses |
| S | Solver graph, either the MTPL cell array or MMTPL joint graph |
| Q, V | Validation feature and response cells |
| edge | One nonnegative validation-by-training weight matrix per task, with a neighbor for each query |

```sh
python bench/tune_octave.py MMTPL --input split.mat --center 1 .1 .01 --out results/custom
```

`--center` follows the MATLAB argument order. For MMTPL this is the paper's λ₃, λ₁, λ₂. The adapter uses p=1. For MTPL, set `--rank` as needed. Each run writes under `OUT/METHOD/SEED`. Use a different output directory to retain an earlier run. In custom mode the selected fit stays on X and Y, and the exported predictions are for validation. Once choices are frozen, use the exported parameters on unseen samples with links to those same training columns.

```matlab
addpath('bench')
load('results/custom/MMTPL/62000/best.mat','theta')
pred = network_predict(newQ,theta,newEdge);
```

## Real data

Follow the [setup and optional kernel instructions](REFINEMENT.md) and [data conventions](DATASETS.md). Single-threaded BLAS is recommended. The inner loop does not receive test responses. Both methods use the paper-specific splits and refitting conventions described in the refinement guide. Two groups of ten splits begin at 60270 and 70270. These are repeated partitions of the same data.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python bench/test_tuning.py
python bench/tune_large.py --check
for seed in 60270 70270
do
  for name in School SARCOS Sales Isolet Parkinsons Computer
  do
    python bench/tune.py MTPL "$name" --seed "$seed" --extra 6
  done
  for name in Computer Parkinsons Housing WQ
  do
    python bench/tune.py MMTPL "$name" --seed "$seed" --extra 6
  done
  for name in RF1 SARCOS
  do
    python bench/tune_large.py "$name" --seed "$seed" --extra 4
  done
  python bench/tune.py MTPL Isolet --metric --seed "$seed" --extra 6
done
python bench/audit_tuning.py results/tuning
```

The audit checks each detected study for the requested seed coverage, finite errors, objective descent and the first validation minimum at each stage. It writes paired differences, sample standard deviations and strict wins to `tuning_summary.csv`. Use `--repeats` for a different number of splits. Check that the desired dataset files are present. Summary rows are grouped by filename and never combine different preprocessing choices.

### How to read the stages

- **v2** retains the validation grid in `refine.py` or the two full-size candidates from `large.py`. MTPL SARCOS here uses the Python tangent initialization for every stage. Its v2 row corresponds to the earlier supplementary study. The earlier Octave main experiment remains available in `mtpl_repeat.py`.
- **schedule** in `tune.py` replaces the first outer iteration of each v2 configuration by one lower-penalty step. Its outer budget is matched to v2. The best configuration is selected independently.
- **warm** selects across the previous grids and two extra starts. Candidates include different pooling strengths, ridge and training-only RBF residual slopes in the original feature dimension. The RBF model supplies initial slopes only. For full-size MMTPL the two extra candidates estimate local residual gradients from training graph edges while retaining initial training predictions.
- **optuna** includes all prior candidates plus the requested number of TPE proposals. The smaller studies reuse training graphs and cache a bounded number of initial factor pairs. Optuna can adjust the initializer, regularizers, step fraction, warm-up length and main iterations. The large study varies local slopes, ridge, residual weight and regularizers. Validation RMSE cannot increase as candidates are added. Held-out RMSE, NMSE and MAE can all increase. This compares tuning policies with different budgets and does not isolate TPE from extra computation.

Use `--extra 0` with `tune.py` to omit Optuna. Use `--ablations` for separate validation of full, global and local predictors and `--pr` for MTPL on PR splits. The PR version of `tune.py` limits RF1 and SARCOS to 2,000 rows per task. `--metric` adds a supervised Isolet metric and must be reported separately. Use different output directories when comparing budgets. CSV search times are cumulative within a split and can include cached fits. They exclude setup and held-out scoring. `schedule` time includes the preceding v2 search.

For a separate fixed-parameter RF1 diagnostic, run `python bench/tune_large.py RF1 --stability-check --seed 80270`. It compares plain ridge, local slopes and stabilized slopes at the second reference configuration. Stabilization floors the local ridge scale at the median training-edge squared distance and clips the norm of each affine correction at its task's training 90th percentile. The intercept compensates so the predictions at the observation centers stay fixed. This check reports all three results and performs no selection. For an Optuna search that uses this guarded start instead of unrestricted slopes, use `python bench/tune_large.py RF1 --stable`. Monitor NMSE separately for responses with low variance. The fixed-parameter diagnostic and guarded search are different experiments.

## Reusing validation winners in Python

With the journal split in `tune.py`, the selected model uses exactly
the training observations already fitted during search. Retain one
winner per search source and ablation, using the first minimum on ties.
Form test predictions only after all trials finish. The default 32 MiB
limit covers the retained coefficient arrays per split, excluding graph,
temporary arrays and the warm-start cache. If the conservative memory
estimate exceeds the limit, retrain the selected configurations. Pass
`--reuse-mib 0` to force that path. The conference split combines training
and validation data before the final fit and always retrains.

A row with `reused=1` reports prediction and scoring time in
`fit_predict_s`. The original fit is included in the search time.
For comparisons of compute, measure the whole experiment including search.
The following runs use the generic Computer initializer. See
[ratings19](ratings19.md) for the separate calibrated study.

~~~sh
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
for model in MTPL MMTPL
do
    python bench/tune.py "$model" Computer --seed 1920270 --repeats 10 --extra 6 --out results/tuning19
done
python bench/audit_tuning.py results/tuning19 --repeats 10
~~~

With the optional native kernels, each search scored eight fixed trials
and six Optuna proposals. The Computer test RMSE averaged 1.61738 for the
initial MTPL grid, 1.61844 with warm candidates and 1.61712 including TPE.
MMTPL averaged 1.56054, 1.55822 and 1.54971 respectively. These stages
have different search budgets. The comparison does not establish that
TPE outperforms another sampler at equal budget.

For MMTPL, rerunning the same ten searches with reuse disabled gave the
same per-trial scores, choices, losses and test metrics. Reuse cut 17
calls to the solver to 14 on each split. Whole-experiment median process
CPU time was 1.053 s without reuse and 0.930 s with reuse. The two orders
alternated by seed on a shared Linux machine. Timing varies with load.
