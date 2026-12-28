# MMTPL small-sample optimization budgets

This paired experiment asks whether extending optimization after the
[v5 starts](power5.md) improves prediction and whether either fusion power
has a stable advantage. Both outer iteration caps, 4 and 12, are fixed
in advance. Each uses two inner steps per block and the original stopping
rule. The budget is an upper bound. Inspect `steps` and `history` to see
which candidates stopped early.

## Reproduce

From the repository root, install the [Python dependencies](TUNING.md)
including Optuna, which the shared RF1 initializer module imports. This
experiment uses a fixed grid. The [data loader](DATASETS.md) accepts a
prepared cache via `--cache PATH`. Use a fresh output folder.

~~~sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python bench/power_path.py --check
python bench/power_path.py --run SARCOS --out results/power/path
python bench/power_path.py --run RF1 --out results/power/path
python bench/power_path.py --audit --out results/power/path
~~~

The two data runs can execute in parallel. For the accelerated configuration
build and export all three libraries in [fast_factor.md](fast_factor.md)
and the [Weber prediction library](REFINEMENT.md) before the commands above.
Use the same library settings for both data runs. The Python fallback
also supports the full protocol. Floating-point reductions may differ
between builds.

The offline self-test verifies agreement with the original four-step
protocol on toy inputs. Perturbing test labels must leave every trial and
selection unchanged. The audit reads only the CSV logs, checks split and
candidate coverage, replays validation decisions and checks that each
short objective history is the exact prefix of the corresponding longer
fit. It creates `summary.csv` when missing or verifies the existing file.
It does not recompute predictions from raw features.

## Controls and interpretation

Seeds 310270 through 310279 define random splits of SARCOS and RF1. For
each seed the two training samples of 100 and 500 rows are nested and
share the same 200 validation rows and 200 test rows. Both powers use
the same training graph, start pair, nominal strengths and step fraction.
The fusion coefficient is scaled to match the initial penalty. Each
budget starts from the same initial parameters and retains the smoothing
schedule from iteration one.

Each `*_trials.csv` stores the full validation grid without test scores.
Selection finishes for both caps before any held-out scoring.

- `independent` minimizes validation RMSE for each exponent separately.
- `joint` minimizes the average validation RMSE across powers at the same
  profile and strength. This diagnoses sensitivity to candidate selection.
- `selected_start_rmse` evaluates the raw start chosen by its own validation
  RMSE. The separate `start_rmse` evaluates the start of the fitted winner.
- `fixed_rmse` scores the shorter budget's validation winner at each cap.
  Comparing this across caps isolates the effect of extra solver steps.
  Comparing `test_rmse` across caps also allows the validation winner to change.

The summary reports mean held-out RMSE, mean accepted steps and counts
of profile or strength changes relative to the short winner. Each
`minus` column gives a mean within-seed RMSE difference. Its suffixes
`sd`, `wins` and `ties` report the sample standard deviation, strict
negative differences and exact ties. The reference for `minus_start` is
the independently selected raw start. `fixed_minus_short` keeps the
short winner fixed, while `minus_short` allows reselection.

Repeated random splits and nested sizes reuse observations. RF1 includes
overlapping lag windows, so the scores measure interpolation. The original
paper's exact permutations are unavailable. Decreasing the training
objective need not improve held-out error. Report both powers and budgets,
including ties and regressions, without choosing a default from these
test scores or treating correlated win counts as independent evidence.
