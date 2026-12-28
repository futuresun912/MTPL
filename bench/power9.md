# Continuation with matched fusion penalties

This small-sample MMTPL experiment compares exponents 1 and 0.5 on RF1
and SARCOS. It separates the contribution of a gradual penalty increase
from changes in initialization and regularization strength. It reuses
the [v5](power5.md) and [v8](power8.md) runners on the same new splits.

## Run

Use the Python dependencies and optional CPU libraries from
[SLOPES.md](SLOPES.md), including Optuna for the shared modules. The
power grid is fixed. Use a fresh output directory and append
`--cache PATH` to each data command to reuse downloaded files.

~~~sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python bench/audit_power9.py --check
out=results/power/v9
for name in RF1 SARCOS
do
  python bench/power9.py "$name" --out "$out"
done
python bench/audit_power9.py --audit "$out"
~~~

For a partial run, `--versions v9` fits only the new pair of schedules.
The audit requires all three versions. It checks the saved logs without
data or native libraries and writes or checks `summary.csv`. The toy
check perturbs test responses and exercises the rejection of broken logs.

## What the comparisons measure

- **previous**, **secant** and **balanced** rerun the v5 and two v8
  protocols. Each protocol has its own validation winners.
- **direct** uses the new starting profiles, training-normalized fusion
  weights and a step fraction of 1/8. It uses up to four outer iterations
  at the final penalties, with two inner steps.
- **path** is the primary new comparison. It has the same profiles,
  weights and total outer iteration cap as direct. Two preliminary steps
  use 1/4 and 1/2 of all three penalties. The best preliminary iterate
  under the final objective, including the original start, seeds up to
  two full-penalty iterations. The solver restarts its smoothing schedule
  at each stage. Under either exponent it records the retained target
  objective values, including only improvements from the preliminary
  steps. The step budget is matched. CPU work can differ.

For both schedules, each of two starts is crossed with two strengths
(1/64 and 1/4). Let E be the sum of squared centered training responses
and F the unscaled graph penalty for the requested exponent at the start.
Use fusion weight `strength * E / F`, assuming positive E and F. Thus both
powers start from the same factors with the same initial fusion cost.
The meaning of strength differs from v8's absolute weight at p = 1.

SARCOS keeps the v8 corrected kernel tangents. RF1 uses two ridge fits,
both with stabilized local secant corrections. The first uses penalty
0.1 n and local fraction 1. The second uses penalty
`0.05 n sqrt(n/100)` and fraction `n/(n+40)`. For this second start,
apply one tenth of the penalty to the current gauge block and center the
ridge at the same-gauge persistence prior from v8. Both discount the bias
penalty by a factor of 100. Input scaling and the training graph remain
unchanged. The block layout assumes the RF1 loader's eight groups of
readings from current to oldest.

## Interpretation

Development used validation scores from permutations 910270–910274 and
910280–910282. Each evaluation seed 930270–930279 gives nested training
prefixes of 100, 200, 300 and 500 rows and disjoint validation and test
sets of 200 each. RF1 lag windows overlap across rows and SARCOS combines
the source files before splitting. Random interpolation results cannot
establish forecasting accuracy. Repeated partitions reuse observations.

The **independent** policy selects the first validation RMSE minimum per
power. The **joint** check selects a common trial by average validation
RMSE. Both finish before test scoring. Each difference subtracts the named
control. `own` scores the selected fit's initial coefficients. `start`
selects between the two unoptimized starts separately by validation RMSE.
Wins require strictly lower errors. Standard deviations use ddof = 1.

For joint choices, `short_ratio_expected` and `long_ratio_expected` count
how often p = 0.5 gives a smaller short-edge ratio or a larger long-edge
ratio than p = 1. Each ratio compares final and initial sums of local
coefficient distances in the lower or upper quartile of nonzero initial
distances. These diagnostics measure relative edge contraction. They do
not by themselves establish better prediction or exact cluster recovery.
