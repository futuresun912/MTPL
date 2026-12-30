# Earlier experiments

[Project home](../README.md) · [Experiment setup](README.md)

These studies document the development of the Python solvers through v18. Use commit `0eaa8eca34b3680d4d2e5ba754b7b4a79e073fd3` to reproduce the older NumPy prediction stopping rule.

## Paired experiments

The Python studies extend the published algorithms. Use the [data guide](DATASETS.md) and [environment instructions](SLOPES.md). The default Computer calibration uses four inner fits. The sparse Parkinsons model is optional.

### v18 comparisons

Use commit `049b0bd38ff4e7a76db6c9b09ca6c4942a2cd38a` for the v17 baseline. The v18 studies separate changes to the factorization, training path and neighbor lookup. The two MATLAB interfaces above remain unchanged.

| Study | Where to start | Main finding |
|---|---|---|
| [Task and local loadings](centering18.md) | `centering18.recenter` and `ratings18.train` | Conditional centering lowered the v17 MMTPL objective by 9.11% on Computer at fixed predictions. Further joint updates beat matched local RMSE on 18/20 splits. The step size explained most of the change from v17. |
| [Small training sets](half18.md) | `half18.train` | Compare a 1 → 0.75 → 0.5 continuation with fixed powers, using the same warm pair and update budget. The path beat fixed 0.5 on RMSE in 52/80 comparisons and fixed 1 in 31/80. Most gains over v15 came from initialization. |
| [Rotated partitions](structure18.md) | `structure18.fit` and `structure18.predict` | On rotated synthetic groups with a high-variance distractor, the mean adjusted Rand index rose from 0.600 to 0.987. Changing neighbor lookup accounted for most of the RMSE reduction. Direct tree routing remained competitive. |
| [Warm-start efficiency](speed18.md) | `refine.Fold` | Distance reuse accelerated the sampled MTPL SARCOS grid by 1.19×, with essentially unchanged MMTPL time. The cache has a 32 MiB payload limit per fold. Set `distance_bytes=0` to disable it. |

For a data-free check, run the scripts below from the repository root with the [Python dependencies](SLOPES.md), including scikit-learn for the partition experiment.

~~~sh
python bench/ratings18.py --check
python bench/half18.py --check
python bench/structure18.py --check
python bench/speed18.py --check
~~~

### v17 comparisons

The v17 studies are optional extensions. Use the [Computer continuation](sharing17.md) with `adaptive=False, controls=False` to keep the v16 calibration and skip the extra sharing search. For RF1, the [guarded predictor](river17.md) needs the current gauge readings alongside the standardized queries. Both MATLAB solvers keep their original interfaces.

| Study | Methods | Matched comparison |
|---|---|---|
| [Task sharing and continuation](sharing17.md) | MTPL and MMTPL | Start joint and local updates at identical effective coefficients on Computer. MMTPL joint lowered RMSE on 19/20 splits and 17/20 in a fixed-penalty follow-up. The gain was small. The additional task-edge tuning showed no clear advantage. |
| [Local prediction shrinkage](river17.md) | MMTPL | On 40 follow-up random RF1 splits, guarded adaptation lowered RMSE, NMSE and MAE versus v16. Removing the guard exposed rare, large NMSE failures. The matched local predictor was nearly tied. |
| [Group recovery and test error](structure17.md) | MMTPL | Select the exponent, strength and checkpoint on validation data. The compact rule improved synthetic group recovery, with mixed prediction results. See the rotated-boundary and direct-tree controls. |
| [Exact neighbor search](speed17.md) | MTPL and MMTPL | Optional native search sped up graph and query preparation by 1.97–2.15× and the measured validation workflows by 1.03–1.17×. Ties, objectives, predictions and choices were preserved in the tests. |

### Previous experiments

Use commit `c2f061ab00198254e04669a458788e180035e1d9` for the v16 baseline.

| Study | Methods | Result and scope |
|---|---|---|
| [Faster geometric median prediction](speed16.md) | MTPL and MMTPL | The native SARCOS and RF1 workloads matched all 92,800 validation predictions byte for byte. Prediction sped up by 1.43–2.30×. The timed grids including fitting sped up by 1.01–1.20×. |
| [RF1 interpolation and local controls](joint16.md) | MMTPL | The lag-aware update reduced mean error at 300 and 500 training rows. The local model given the same update nearly matched the joint fit. Use `controls=False` for joint fitting alone. |
| [RF1 file-order holdouts](ordered16.md) | MMTPL | Fit increments over current readings, then optionally damp and calibrate them. Report the original and shifted windows separately from an exploratory follow-up. File order does not verify physical timestamps. |
| [Synthetic group and feature recovery](structure16.md) | MMTPL | After exact fusion and pruning, p = 0.5 improved mean group recovery across four conditions. The same runs favored p = 1 for mean test RMSE. |

These experiments leave the two MATLAB entry points and defaults unchanged. The RF1 increment representation, calibration and synthetic polishing are optional extensions. Use commit `caeca9a0aeff929a1f93429c5f1ad2c70acb4e57` for the v15 timing baseline.

### Additional comparisons

| Study | Methods | What to check |
|---|---|---|
| [Computer calibration and prediction reuse](ratings15.md) | MTPL and MMTPL | Verify the same 14 candidates, validation decisions and predictions as v14. Use `full_only=True` to skip the two controls when appropriate. |
| [Sparse corrections and day holdouts](voice15.md) | MMTPL | Compare the joint model with dense and equally sparse local models. Keep row and grouped-day results separate and inspect low-variance subjects. |
| [RF1 edge-normalized slopes](river15.md) | MMTPL | Compare the initial predictor with the fitted model and v14 across training sizes. The ordered holdout and midpoint follow-up have separate summaries. |
| [Matched graph powers](half15.md) | MMTPL | Test a coefficient-preserving scaling step with both exponents. Compare the original objectives within each exponent and the validation-selected errors across exponents. |
| [Warm grid and Optuna](tune12.md) | MTPL and MMTPL | Replay validation decisions and compare equal outer search budgets. |

The optional studies have different tradeoffs. A smaller training objective can accompany a higher test error. On Parkinsons, compare the compact joint model with both the equally compact local model and the unrestricted dense fit. The random row split can place recordings from one subject and day in multiple partitions. The grouped experiment keeps those days separate.

<details>
<summary>Earlier experiments and ablation guides</summary>

Use commit `e4c716b9b599c12af6d2a2cacc1c228f9c6ad894` for the original v14 timing workflow.

| Study | Methods | What to check |
|---|---|---|
| [Computer validation and covariance](ratings14.md) | MTPL and MMTPL | Compare the four-fold workflow with v13 and test the optional batched LDLᵀ solver. |
| [Tight loading budgets and day holdouts](voice14.md) | MMTPL | Compare shared and local rows at the same storage limit. Check effective zeros, repeated recording days, near-zero test variance and Optuna. |
| [Task-specific starts and short fits](power14.md) | MMTPL | Compare both fusion exponents on RF1 and SARCOS. Check the raw start, short run and continuation before enabling extra steps. |

The v13 studies cover [four-fold and two-fold timing](ratings13.md), [sparse loading storage](voice13.md) and [automatic exponent selection](power13.md). To repeat the original v13 timing comparison with its exact code, use commit `8466894821cee04623f15f5b794bfd19599e9a86`.

The [cross-fitted Computer study](ratings12.md) learns a calibration from four inner fits for each method. Validate both the original test split and three complete rotations through the ratings catalogue. In [the Parkinsons study](voice12.md), MMTPL uses a projected training-graph correction and a bounded adjustment for repeated scores. A [separate diagnostic](variance12.md) counts how often a random holdout can have very small variance.

For [joint-only selection](tune12.md), use the fixed grid or optional Optuna search. Both start from eight common profiles. The [speed checks](speed12.md) compare identical workflows under different CPU schedules. [Training costs](cost12.py) include the extra calibration fits. These Python experiments extend the published methods and leave the two MATLAB entry points unchanged.

The [Computer calibration study](ratings11.md) compares MTPL and MMTPL with their uncalibrated fits. It records undefined task NMSE, adds a pooled error ratio and repeats cross-validation so every rating is tested. The [Parkinsons study](voice11.md) compares MMTPL with a matched local control and measures the penalty change at identical predictions.

The [seven-size study](power11.md) compares MMTPL fusion powers on SARCOS and RF1. These experiments are optional extensions. They keep the MATLAB solvers and defaults unchanged. The [pipeline benchmark](check_pipeline.py) checks v10 numerical agreement and times individual operations separately from complete validation runs.

The [shared residual study](TRANSFER.md) tests an MTPL low-rank start on Computer and MMTPL task corrections on Computer and Parkinsons. A local-only control receives the same task information. The joint-only API supports a fixed grid and warm-started Optuna tuning.

The [small-sample update](power10.md) keeps predictions at training centers fixed during a local proposal on RF1 and SARCOS. The [CPU benchmark](check_cache.py) checks both methods with scalar and vectorized graph distances.

The [MMTPL residual study](RESIDUAL.md) starts with a task-linear predictor and compares joint refinement with a residual proposal and both single-level models. It includes a separate supervised acoustic transform and a fixed-profile replay.

The [matched fusion study](power9.md) compares direct and gradual regularization at both exponents on RF1 and SARCOS. The [full-fit benchmark](check_speed.py) checks CPU time and numerical agreement for MTPL and MMTPL against the preceding native kernels.

The [local slope study](SLOPES.md) compares MMTPL with its unoptimized start and independently tuned single-level models. It includes a 14-trial fixed grid, an Optuna search, a smaller local step and a check for duplicate global configurations.

The [Housing study](housing.md) compares MTPL and MMTPL on the same splits and separates changes to initialization from changes to input features. The [small-sample comparison](power8.md) evaluates both MMTPL fusion exponents on RF1 and SARCOS. The [CPU checks](check_reduced.py) measure training and metric calculation separately against the previous implementation.

The [MMTPL decomposition study](JOINT.md) tests the two levels on Computer, Parkinsons and WQ. It compares independently tuned models, identical profiles and single components of the fitted model. The [post-fit scaling audit](factor_scale.md) checks both methods at fixed predictions. The [Weber benchmark](weber.md) measures native prediction separately from training.

The [matched initialization study](CONTROLLED.md) compares both methods with independently tuned starting predictors on Computer and Parkinsons. It includes fixed and Optuna searches, MMTPL level ablations and a separate supervised extension for repeated rating designs.

The [small-sample study](power_path.md) checks how the MMTPL exponent interacts with the iteration budget on SARCOS and RF1. The [optional C++ factor update](fast_factor.md) covers both batched solvers and includes numerical checks and paired CPU timing.

The [robust initialization guide](ROBUST.md) covers MTPL on School and MMTPL on Computer, WQ and Parkinsons. It also includes validation-selected starting models for small samples, a synthetic boundary test, and an optional C++ coefficient update for both methods.

The [experiment guide](PAIRED.md) covers both batched Python solvers and the optional C++ edge kernel.

</details>

| Method | Question | Workflow |
|---|---|---|
| MTPL | Do partially pooled estimates improve the starting coefficients? | [Warm starts on four regression datasets](MT_SEARCH.md) |
| MMTPL | Does the full model improve on independently tuned local and global models? | [Three-level comparison and factor balancing](PAIRED.md) |
| MMTPL | Can training-only derivative bounds limit RF1 errors? | [RMSE and NMSE validation](RF_GUARD.md) |
| MMTPL | Does stronger grouping translate to lower small-sample error? | [Paired graph exponents](HALF_PAIR.md) |

Each study saves the validation trials separately from held-out metrics. The scripts report unfavorable differences as well as improvements. Compare the fitted model with the warm start alone when interpreting these results.

## Additional validation and acceleration

The [updated experiment guide](REFINEMENT.md) includes a local ridge start for MTPL, optional fused-component updates for MMTPL, and independent validation of the global and local ablations. It explains the matched splits, training-only preprocessing and timing controls. The original APIs and demo commands remain available.

```matlab
addpath('MTPL', 'MMTPL', 'bench')
mtpl_sarcos('results/mtpl_sarcos.csv')
mmtpl_support('results')
```
