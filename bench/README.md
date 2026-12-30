# Experiments

## Quick navigation

- [Computer](ratings19.md) compares a fully independent baseline, shared models and the effect of refitting.
- [RF1](river19.md) separates interpolation from gap-separated evaluation.
- [Synthetic tasks](structure19.md) compares group recovery and prediction under linear and curved boundaries.
- [Optuna](TUNING.md) describes the two solver backends, warm-up schedules and checkpoint reuse.
- [Experiment index through v18](EXPERIMENTS.md) includes earlier datasets, ablations and benchmarks.

Run `python bench/verify.py` for checks without datasets. Use `--native` on Linux to build temporary C++ kernels. For a directory containing the four v19 results subdirectories (`computer`, `rf`, `structure`, `tuning`), run from the repository root with the pinned [dependencies](requirements.txt).

~~~sh
python bench/verify.py --audit /path/to/results
python bench/verify.py --native --replay /path/to/results
~~~

The offline audit reads recorded trials and scores and recomputes selection checks and summaries. Replay additionally refits first seeds and needs the original [data cache](DATASETS.md) and numerical environment. Keep raw data and generated output outside source control.

For the additional solvers, improved warm starts, paired ablations and second set of splits, see [matched and fresh comparisons](REFINEMENT.md).

Run commands from the repository root. The two MATLAB functions are the main implementations. The repeated holdouts use a separate vectorized Python implementation of the same two objectives with a short alternating gradient solver. Its iterates and initial values can differ from MATLAB. Training-only centering introduces an unpenalized task offset in the main Python runs.

## Offline MATLAB and Octave

```matlab
run_tests
addpath('MTPL','MMTPL','bench')
mtpl_synthetic()
mmtpl_synthetic()
sarcos_demo('results/sarcos_demo.csv')
```

The synthetic evaluators use the released penalty values, ranks and graphs. Ground-truth parameters are used for scoring only. The MTPL support metric maximizes the overlap over latent row permutations for each task separately. For MMTPL the clustering score uses the known number of distinct ground-truth parameter groups at evaluation time. It is a test of separation with known group counts.

For the timing experiment, clone the upstream versions into sibling folders.

```sh
git clone https://github.com/JiankunWang912/MTPL.git ../MTPL-upstream
git -C ../MTPL-upstream checkout 02ba30ea02e8d24f35b724d3f07bb581d63009e3
git clone https://github.com/JiankunWang912/MMTPL.git ../MMTPL-upstream
git -C ../MMTPL-upstream checkout d5181dc0b0f87a887d353ac5b5c2631e8a079829
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
octave-cli -qf --eval "addpath('bench'); benchmark_upstream('../MTPL-upstream','../MMTPL-upstream','results/timing.csv');"
```

The benchmark converts toolbox calls in temporary copies of the reference scripts to Octave-compatible operations. There is one warm-up, then five timed pairs in alternating order. It checks initial objective agreement and independently reconstructs each terminal objective. It caps outer, graph and inner iterations at 3, 3 and 12. This measures a short training budget. Recheck on your hardware for MATLAB runtime or time to a fixed quality level.

## Repeated holdouts

Use Python 3.10 or later with NumPy, SciPy and scikit-learn. See [data conventions](DATASETS.md) for sources, checksums in the loader, and limitations. The full evaluations use all available rows with the exception of the IJCAI SARCOS experiment, which uses the published 1,000-row sample per task. Repeated holdouts do not reconstruct unpublished row indices.

```sh
python -m pip install numpy scipy scikit-learn unlzw3
# Optional Linux acceleration for weighted geometric medians
c++ -std=c++17 -O3 -shared -fPIC bench/weber.cpp -o weber.so
export MTPL_WEBER_LIB="$PWD/weber.so"
python bench/test_models.py
python bench/run_holdouts.py --cache .cache
python bench/summarize.py
```

Omit the compiler and export lines to use the NumPy fallback. The native kernel stops individual queries at a tighter threshold. The two implementations may differ slightly. The Python tests check the ordered graph objective, ablations, tied neighbors, streaming versus in-memory updates, geometric medians and metric handling. A single run can be launched with `python bench/confirm.py MTPL School --cache .cache --repeats 1`. The two largest PR datasets use `python bench/large.py SARCOS` and `python bench/large.py RF1`.

- For MTPL, train/validation/test fractions are 60/20/20, with refitting on the initial 80% after validation as in the released SARCOS example. For MMTPL the split is 70/20/10, with no refit. Counts are rounded within tasks. SARCOS (PR), WQ and RF1 share row splits across outputs. All other tasks split independently.
- Inputs are standardized using training data. Isolet uses 100 training PCs and a common scale to preserve the relative PCA variances. Housing uses a training min–max transformation of each target. The offset for centering each response is fitted again on the combined development set when refitting MTPL.
- Seeds 30270–30279 are used in the primary runs. The short list in `confirm.plans` is selected by validation RMSE on each split. The two large problems use the same MMTPL updates in smaller memory blocks. Hyperparameters include initialization parameters. The cost cap is four outer iterations with three steps per block. These experiments use a smaller budget than the papers' exhaustive grids and 1,000-iteration ceilings.
- Each ablation is trained after disabling the global or local coefficient block and uses the full model's selected configuration. All variants share the training response offset. SARCOS (PR) and RF1 ablations use a separate random subset of 2,000 samples per task. The full-size runs of those two datasets are used in the Table 2 comparison.
- For every task, RMSE is the square root of its MSE and NMSE is MSE divided by the sample variance of the test responses. Task scores are weighted by test counts. The MATLAB evaluation returns undefined NMSE if any task has zero variance. The Python summaries provide a diagnostic NMSE over valid tasks and count exclusions in `undefined`. Such NMSEs are excluded from the success tally.
- `holdouts.csv` stores the exact split seed, sample counts, validation scores, initialization and penalties, accepted update count, training objective and errors. `n_train` counts the final training rows across tasks. For refits this count includes the validation samples. Rank applies only to MTPL. Cap zero means no additional sampling limit.

## Additional studies

```sh
python bench/features.py --cache .cache
python bench/warm_start.py --cache .cache
python bench/warm_start.py --cache .cache --extended
python bench/mmtpl_half.py --cache .cache --octave octave-cli
python bench/mmtpl_half.py --cache .cache --sizes 800 1200 1800 --repeats 10 --append
```

- `features.py` provides separately reported quadratic SARCOS and Nyström RBF Isolet extensions with matched ridge controls. The selected initialization regularizer is also used for the control. These two runs use the same split seeds as the linear models.
- `warm_start.py` estimates a Gaussian distribution over task weights by EM on training rows and initializes the original models at the posterior means. It reports the initial predictor as a control. The extended search includes earlier stopping. These additional studies use seeds 40270–40279 and 50270–50279, respectively. They are distinct from the primary table.
- `mmtpl_half.py` uses Octave and the MATLAB MMTPL solver for the PR Table 4 sensitivity test. Each of the ten seeds 9500–9509 uses matched training sets for both p values, 200 validation and 200 test observations. The first n training examples are nested across sizes. The regularization weight is scaled by the directed edge count raised to 1−1/p to compare penalty scales. Two alternatives per p are selected by validation RMSE, with at most five outer steps.
- The pilot used seeds 20270–20279, a different short grid and no refit. Run `python bench/run_holdouts.py --pilot` to regenerate it. All studies reuse public datasets, so the new random partitions should be treated as repeatability checks. No independent external cohort or claim of statistical superiority is implied.
