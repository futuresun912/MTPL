# MTPL and MMTPL

Two least-squares methods for multi-task personalized learning. Each task has a shared predictor and a correction for each training observation. The two papers use different factorizations, different graphs and different regularizers.

| | [MTPL · IJCAI 2022](MTPL/) | [MMTPL · Pattern Recognition 2025](MMTPL/) |
|---|---|---|
| Solver | [Least_MTPL.m](MTPL/Least_MTPL.m) | [Least_MMTPL.m](MMTPL/Least_MMTPL.m) |
| Predictor | `(A + B{t}) * (g0 + gi)` | `A(:,t) .* (b0 + bi)` |
| Sharing | Common and task-specific latent bases, rank K | Feature-wise factors, shared row support and grouping across tasks |
| Graph | Separate local graph per task | One graph with task nodes and local nodes |
| Penalties in MATLAB order | Squared basis norms, graph fusion, loading L1 | Row L2,1, graph fusion, coefficient L1 |
| Example | [mtpl_synthetic.m](MTPL/mtpl_synthetic.m) | [mmtpl_synthetic.m](MMTPL/mmtpl_synthetic.m) |

**Parameter order matters.** For MMTPL the MATLAB arguments correspond to the journal's λ₃, λ₁, λ₂ in that order. Set `opts.p = 1` for MMTPL or `opts.p = 0.5` for the quasi-norm extension. MTPL has a latent dimension K. MMTPL has no K.

## Run locally

Open the repository root in MATLAB or GNU Octave. The following examples run offline. The two solvers use core numerical operations and require no Statistics toolbox. Tests were run with GNU Octave 9.4.0.

```matlab
run_tests
addpath('MTPL', 'MMTPL', 'bench')
mtpl_synthetic()
mmtpl_synthetic()
sarcos_demo('results/sarcos_demo.csv')
```

The synthetic demos write fresh CSV files under `results/`. They use the supplied training graphs, which already contain group information. The SARCOS demo selects hyperparameters on the validation split, combines training and validation observations, then evaluates both models and ridge regression on the same held-out samples. Linear and quadratic feature maps have separate results.

## Warm starts and optional hyperparameter search

Both solvers accept `opts.warmSteps` (default 0). They score candidate starts at the requested final penalties and retain the original factors if needed. Use validation to choose whether to enable warm-up. The [tuning guide](bench/TUNING.md) explains how to search the three penalties and warm-up length with Optuna, export a MATLAB model for your own data, and audit paired experiments.

```sh
python bench/tune_octave.py MTPL --trials 8 --warm-steps 2
python bench/tune_octave.py MMTPL --trials 8 --warm-steps 2
```

These optional examples require GNU Octave, Python, NumPy, SciPy and Optuna. The MATLAB solvers and offline demos have no Optuna dependency.

## Python experiments and checks

The Python backend implements the two objectives with a short alternating solver. The studies below also use data-specific initialization and prediction rules. Their scores depend on the split, the refit policy and how queries are routed. The MATLAB entry points above retain the published model forms.

| Goal | Entry point | What the controls show |
|---|---|---|
| [Computer ratings](bench/ratings19.md) | `ratings19.train` | Compare 190 independent fits with joint fitting. Disable task edges from the pilot through calibration and the final fit. Report training-only and post-selection refits separately. |
| [RF1](bench/river19.md) | `river19.train` for interpolation, `damping16.calibrate` for ordered windows | Aligning histories lowered random-split RMSE by 3.6% and 10.7% at 100 and 200 rows. It performed poorly on gap-separated windows. |
| [Nonlinear regions](bench/structure19.md) | `structure19.fit` | Compare one-dimensional and multivariate partitions, neighbor lookup, leaf routing and direct trees on three synthetic designs. |
| [Warm starts and Optuna](bench/TUNING.md) | `bench/tune.py` | Retain winning coefficients when the training rows stay the same. On Computer this cut the MMTPL search and evaluation from 17 fits to 14 with identical scores. |

Use a Python 3.12 environment for the pinned dependencies. Both checks below run offline after installation. The second compiles five optional kernels in a temporary directory on Linux with a C++17 compiler.

~~~sh
python -m pip install -r bench/requirements.txt
python bench/verify.py
python bench/verify.py --native
~~~

See [data sources and split caveats](bench/DATASETS.md), [experiment setup](bench/README.md), [earlier comparisons](bench/EXPERIMENTS.md) and [local output conventions](results/README.md). The checks cover rank-one MTPL initialization, validation isolation, per-query geometric medians, objective descent and consistency of the independent models. For v18 or older NumPy results, use the [v18 snapshot](https://github.com/futuresun912/MTPL/tree/0eaa8eca34b3680d4d2e5ba754b7b4a79e073fd3).

## Fit new tasks

Each cell of `X` is a features-by-observations training matrix. The matching `Y` cell is a vector. Each cell of `Q` contains query features for the corresponding task. Fit any input transformations on the training rows and apply those transformations to the queries. Append a constant row if fitting an intercept.

```matlab
addpath('MTPL', 'MMTPL', 'bench')
[S, R, nn] = network_graph(X, Q, 5, 0.01);

% MTPL, with seven latent bases
o = struct('init', 1, 'nIterOut', 60, 'absTol', 1e-5);
[theta, stats, A, B, G] = Least_MTPL(X, Y, S, 1, 0.25, 0.0625, 7, o);
prediction_mtpl = network_predict(Q, theta, nn);

% MMTPL, using a joint task and sample graph
o = struct('init', 2, 'p', 1, 'nIterOut', 100, 'absTol', 1e-3);
[theta, stats, A, B] = Least_MMTPL(X, Y, R, 1, 0.25, 0.0625, o);
prediction_mmtpl = network_predict(Q, theta, nn);
```

These settings illustrate the API. Choose regularization on a separate validation set. For MTPL, `S{t}` has one row per training observation. For MMTPL, `R` uses a task node followed by that task's local nodes, repeated for each task. Both solvers count ordered graph pairs. The returned `theta{t}` already includes the task-wide term. Prediction computes a weighted geometric median over neighboring parameter vectors.

## Implementation and evaluation

- MTPL uses sparse graph reweighting, a direct row-wise tensor design for small basis updates and matrix-free conjugate gradients for large systems. The optional `init=2` exploits disconnected cliques and checks the original objective.
- MMTPL uses edge-wise reweighting, diagonal majorization, accelerated proximal steps and factor rescaling. The optional `init=3` initializes from training graph components. Both methods accept `init=0` for seeded random starts.
- The [experiment guide](bench/README.md) covers the independent batched Python implementations, paired ablations, nonlinear feature experiments, and upstream timing. See [data sources and split caveats](bench/DATASETS.md) and the [guide to local output files](results/README.md). Timings use equal iteration caps. Some published results and ablation conclusions remain unmatched.

## Provenance and citations

This repository provides optimized implementations based on [JiankunWang912/MTPL](https://github.com/JiankunWang912/MTPL/tree/02ba30ea02e8d24f35b724d3f07bb581d63009e3) and [JiankunWang912/MMTPL](https://github.com/JiankunWang912/MMTPL/tree/d5181dc0b0f87a887d353ac5b5c2631e8a079829). The three demo MAT files are unchanged from those releases. Data rights and terms remain with the respective providers.

Cite the paper corresponding to the method used. Both entries are in [CITATIONS.bib](CITATIONS.bib).

- **MTPL** · Jiankun Wang and Lu Sun. [Multi-Task Personalized Learning with Sparse Network Lasso](https://doi.org/10.24963/ijcai.2022/488). IJCAI 2022, pp. 3516–3522.
- **MMTPL** · Jiankun Wang, Luhuan Fei and Lu Sun. [Multi-level network Lasso for multi-task personalized learning](https://doi.org/10.1016/j.patcog.2024.111213). Pattern Recognition, 161, 111213, 2025.
