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

## Paired experiments

The Python studies extend the published algorithms. Use the [data guide](bench/DATASETS.md) and [environment instructions](bench/SLOPES.md). The default Computer calibration uses four inner fits. The sparse Parkinsons model is optional.

### Current experiments

Use commit `049b0bd38ff4e7a76db6c9b09ca6c4942a2cd38a` for the v17 baseline. The v18 studies separate changes to the factorization, training path and neighbor lookup. The two MATLAB interfaces above remain unchanged.

| Study | Where to start | Main finding |
|---|---|---|
| [Task and local loadings](bench/centering18.md) | `centering18.recenter` and `ratings18.train` | Conditional centering lowered the v17 MMTPL objective by 9.11% on Computer at fixed predictions. Further joint updates beat matched local RMSE on 18/20 splits. The step size explained most of the change from v17. |
| [Small training sets](bench/half18.md) | `half18.train` | Compare a 1 → 0.75 → 0.5 continuation with fixed powers, using the same warm pair and update budget. The path beat fixed 0.5 on RMSE in 52/80 comparisons and fixed 1 in 31/80. Most gains over v15 came from initialization. |
| [Rotated partitions](bench/structure18.md) | `structure18.fit` and `structure18.predict` | On rotated synthetic groups with a high-variance distractor, the mean adjusted Rand index rose from 0.600 to 0.987. Changing neighbor lookup accounted for most of the RMSE reduction. Direct tree routing remained competitive. |
| [Warm-start efficiency](bench/speed18.md) | `refine.Fold` | Distance reuse accelerated the sampled MTPL SARCOS grid by 1.19×, with essentially unchanged MMTPL time. The cache has a 32 MiB payload limit per fold. Set `distance_bytes=0` to disable it. |

For a data-free check, run the scripts below from the repository root with the [Python dependencies](bench/SLOPES.md), including scikit-learn for the partition experiment.

~~~sh
python bench/ratings18.py --check
python bench/half18.py --check
python bench/structure18.py --check
python bench/speed18.py --check
~~~

### v17 comparisons

The v17 studies are optional extensions. Use the [Computer continuation](bench/sharing17.md) with `adaptive=False, controls=False` to keep the v16 calibration and skip the extra sharing search. For RF1, the [guarded predictor](bench/river17.md) needs the current gauge readings alongside the standardized queries. Both MATLAB solvers keep their original interfaces.

| Study | Methods | Matched comparison |
|---|---|---|
| [Task sharing and continuation](bench/sharing17.md) | MTPL and MMTPL | Start joint and local updates at identical effective coefficients on Computer. MMTPL joint lowered RMSE on 19/20 splits and 17/20 in a fixed-penalty follow-up. The gain was small. The additional task-edge tuning showed no clear advantage. |
| [Local prediction shrinkage](bench/river17.md) | MMTPL | On 40 follow-up random RF1 splits, guarded adaptation lowered RMSE, NMSE and MAE versus v16. Removing the guard exposed rare, large NMSE failures. The matched local predictor was nearly tied. |
| [Group recovery and test error](bench/structure17.md) | MMTPL | Select the exponent, strength and checkpoint on validation data. The compact rule improved synthetic group recovery, with mixed prediction results. See the rotated-boundary and direct-tree controls. |
| [Exact neighbor search](bench/speed17.md) | MTPL and MMTPL | Optional native search sped up graph and query preparation by 1.97–2.15× and the measured validation workflows by 1.03–1.17×. Ties, objectives, predictions and choices were preserved in the tests. |

### Previous experiments

Use commit `c2f061ab00198254e04669a458788e180035e1d9` for the v16 baseline.

| Study | Methods | Result and scope |
|---|---|---|
| [Faster geometric median prediction](bench/speed16.md) | MTPL and MMTPL | The native SARCOS and RF1 workloads matched all 92,800 validation predictions byte for byte. Prediction sped up by 1.43–2.30×. The timed grids including fitting sped up by 1.01–1.20×. |
| [RF1 interpolation and local controls](bench/joint16.md) | MMTPL | The lag-aware update reduced mean error at 300 and 500 training rows. The local model given the same update nearly matched the joint fit. Use `controls=False` for joint fitting alone. |
| [RF1 file-order holdouts](bench/ordered16.md) | MMTPL | Fit increments over current readings, then optionally damp and calibrate them. Report the original and shifted windows separately from an exploratory follow-up. File order does not verify physical timestamps. |
| [Synthetic group and feature recovery](bench/structure16.md) | MMTPL | After exact fusion and pruning, p = 0.5 improved mean group recovery across four conditions. The same runs favored p = 1 for mean test RMSE. |

These experiments leave the two MATLAB entry points and defaults unchanged. The RF1 increment representation, calibration and synthetic polishing are optional extensions. Use commit `caeca9a0aeff929a1f93429c5f1ad2c70acb4e57` for the v15 timing baseline.

### Additional comparisons

| Study | Methods | What to check |
|---|---|---|
| [Computer calibration and prediction reuse](bench/ratings15.md) | MTPL and MMTPL | Verify the same 14 candidates, validation decisions and predictions as v14. Use `full_only=True` to skip the two controls when appropriate. |
| [Sparse corrections and day holdouts](bench/voice15.md) | MMTPL | Compare the joint model with dense and equally sparse local models. Keep row and grouped-day results separate and inspect low-variance subjects. |
| [RF1 edge-normalized slopes](bench/river15.md) | MMTPL | Compare the initial predictor with the fitted model and v14 across training sizes. The ordered holdout and midpoint follow-up have separate summaries. |
| [Matched graph powers](bench/half15.md) | MMTPL | Test a coefficient-preserving scaling step with both exponents. Compare the original objectives within each exponent and the validation-selected errors across exponents. |
| [Warm grid and Optuna](bench/tune12.md) | MTPL and MMTPL | Replay validation decisions and compare equal outer search budgets. |

The optional studies have different tradeoffs. A smaller training objective can accompany a higher test error. On Parkinsons, compare the compact joint model with both the equally compact local model and the unrestricted dense fit. The random row split can place recordings from one subject and day in multiple partitions. The grouped experiment keeps those days separate.

<details>
<summary>Earlier experiments and ablation guides</summary>

Use commit `e4c716b9b599c12af6d2a2cacc1c228f9c6ad894` for the original v14 timing workflow.

| Study | Methods | What to check |
|---|---|---|
| [Computer validation and covariance](bench/ratings14.md) | MTPL and MMTPL | Compare the four-fold workflow with v13 and test the optional batched LDLᵀ solver. |
| [Tight loading budgets and day holdouts](bench/voice14.md) | MMTPL | Compare shared and local rows at the same storage limit. Check effective zeros, repeated recording days, near-zero test variance and Optuna. |
| [Task-specific starts and short fits](bench/power14.md) | MMTPL | Compare both fusion exponents on RF1 and SARCOS. Check the raw start, short run and continuation before enabling extra steps. |

The v13 studies cover [four-fold and two-fold timing](bench/ratings13.md), [sparse loading storage](bench/voice13.md) and [automatic exponent selection](bench/power13.md). To repeat the original v13 timing comparison with its exact code, use commit `8466894821cee04623f15f5b794bfd19599e9a86`.

The [cross-fitted Computer study](bench/ratings12.md) learns a calibration from four inner fits for each method. Validate both the original test split and three complete rotations through the ratings catalogue. In [the Parkinsons study](bench/voice12.md), MMTPL uses a projected training-graph correction and a bounded adjustment for repeated scores. A [separate diagnostic](bench/variance12.md) counts how often a random holdout can have very small variance.

For [joint-only selection](bench/tune12.md), use the fixed grid or optional Optuna search. Both start from eight common profiles. The [speed checks](bench/speed12.md) compare identical workflows under different CPU schedules. [Training costs](bench/cost12.py) include the extra calibration fits. These Python experiments extend the published methods and leave the two MATLAB entry points unchanged.

The [Computer calibration study](bench/ratings11.md) compares MTPL and MMTPL with their uncalibrated fits. It records undefined task NMSE, adds a pooled error ratio and repeats cross-validation so every rating is tested. The [Parkinsons study](bench/voice11.md) compares MMTPL with a matched local control and measures the penalty change at identical predictions.

The [seven-size study](bench/power11.md) compares MMTPL fusion powers on SARCOS and RF1. These experiments are optional extensions. They keep the MATLAB solvers and defaults unchanged. The [pipeline benchmark](bench/check_pipeline.py) checks v10 numerical agreement and times individual operations separately from complete validation runs.

The [shared residual study](bench/TRANSFER.md) tests an MTPL low-rank start on Computer and MMTPL task corrections on Computer and Parkinsons. A local-only control receives the same task information. The joint-only API supports a fixed grid and warm-started Optuna tuning.

The [small-sample update](bench/power10.md) keeps predictions at training centers fixed during a local proposal on RF1 and SARCOS. The [CPU benchmark](bench/check_cache.py) checks both methods with scalar and vectorized graph distances.

The [MMTPL residual study](bench/RESIDUAL.md) starts with a task-linear predictor and compares joint refinement with a residual proposal and both single-level models. It includes a separate supervised acoustic transform and a fixed-profile replay.

The [matched fusion study](bench/power9.md) compares direct and gradual regularization at both exponents on RF1 and SARCOS. The [full-fit benchmark](bench/check_speed.py) checks CPU time and numerical agreement for MTPL and MMTPL against the preceding native kernels.

The [local slope study](bench/SLOPES.md) compares MMTPL with its unoptimized start and independently tuned single-level models. It includes a 14-trial fixed grid, an Optuna search, a smaller local step and a check for duplicate global configurations.

The [Housing study](bench/housing.md) compares MTPL and MMTPL on the same splits and separates changes to initialization from changes to input features. The [small-sample comparison](bench/power8.md) evaluates both MMTPL fusion exponents on RF1 and SARCOS. The [CPU checks](bench/check_reduced.py) measure training and metric calculation separately against the previous implementation.

The [MMTPL decomposition study](bench/JOINT.md) tests the two levels on Computer, Parkinsons and WQ. It compares independently tuned models, identical profiles and single components of the fitted model. The [post-fit scaling audit](bench/factor_scale.md) checks both methods at fixed predictions. The [Weber benchmark](bench/weber.md) measures native prediction separately from training.

The [matched initialization study](bench/CONTROLLED.md) compares both methods with independently tuned starting predictors on Computer and Parkinsons. It includes fixed and Optuna searches, MMTPL level ablations and a separate supervised extension for repeated rating designs.

The [small-sample study](bench/power_path.md) checks how the MMTPL exponent interacts with the iteration budget on SARCOS and RF1. The [optional C++ factor update](bench/fast_factor.md) covers both batched solvers and includes numerical checks and paired CPU timing.

The [robust initialization guide](bench/ROBUST.md) covers MTPL on School and MMTPL on Computer, WQ and Parkinsons. It also includes validation-selected starting models for small samples, a synthetic boundary test, and an optional C++ coefficient update for both methods.

The [experiment guide](bench/PAIRED.md) covers both batched Python solvers and the optional C++ edge kernel.

</details>

| Method | Question | Workflow |
|---|---|---|
| MTPL | Do partially pooled estimates improve the starting coefficients? | [Warm starts on four regression datasets](bench/MT_SEARCH.md) |
| MMTPL | Does the full model improve on independently tuned local and global models? | [Three-level comparison and factor balancing](bench/PAIRED.md) |
| MMTPL | Can training-only derivative bounds limit RF1 errors? | [RMSE and NMSE validation](bench/RF_GUARD.md) |
| MMTPL | Does stronger grouping translate to lower small-sample error? | [Paired graph exponents](bench/HALF_PAIR.md) |

Each study saves the validation trials separately from held-out metrics. The scripts report unfavorable differences as well as improvements. Compare the fitted model with the warm start alone when interpreting these results.

## Additional validation and acceleration

The [updated experiment guide](bench/REFINEMENT.md) includes a local ridge start for MTPL, optional fused-component updates for MMTPL, and independent validation of the global and local ablations. It explains the matched splits, training-only preprocessing and timing controls. The original APIs and demo commands remain available.

```matlab
addpath('MTPL', 'MMTPL', 'bench')
mtpl_sarcos('results/mtpl_sarcos.csv')
mmtpl_support('results')
```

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

Cite the paper corresponding to the method used. [Download both BibTeX entries](CITATIONS.bib).

```bibtex
@inproceedings{wang2022mtpl,
  author    = {Wang, Jiankun and Sun, Lu},
  title     = {Multi-Task Personalized Learning with Sparse Network Lasso},
  booktitle = {Proceedings of the Thirty-First International Joint Conference on Artificial Intelligence (IJCAI-22)},
  pages     = {3516--3522},
  year      = {2022},
  doi       = {10.24963/ijcai.2022/488},
  url       = {https://doi.org/10.24963/ijcai.2022/488}
}

@article{wang2025mmtpl,
  author  = {Wang, Jiankun and Fei, Luhuan and Sun, Lu},
  title   = {Multi-level network Lasso for multi-task personalized learning},
  journal = {Pattern Recognition},
  volume  = {161},
  pages   = {111213},
  year    = {2025},
  doi     = {10.1016/j.patcog.2024.111213},
  url     = {https://doi.org/10.1016/j.patcog.2024.111213}
}
```
