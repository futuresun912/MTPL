# MMTPL powers with training-graph warm starts

This small-sample study compares the two fusion exponents on RF1 and
SARCOS. The [earlier four-step protocol](power5.md) is rerun on the same
splits. Each version uses two profiles crossed with two nominal strengths,
1/64 and 1/4, for **each** exponent. Each fit has at most four outer
iterations, two inner updates and a 0.25 step fraction. The common solver
checks the exact objective at the requested exponent. No parameter search
uses held-out scores.

## Run and check

Run from the repository root with the [Python dependencies](TUNING.md),
including Optuna for the shared initializer module. Use a fresh output
folder. The fixed grid issues no Optuna proposals. To match accelerated
runs use the [edge, coefficient and factor libraries](fast_factor.md)
and [native Weber prediction](weber.md) for both scripts. For a prepared
[data cache](DATASETS.md), append `--cache PATH` to both data commands.

~~~sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python bench/audit_power8.py --check
out=results/power/v8
for data in SARCOS RF1
do
  python bench/power5.py "$data" --out "$out/previous" --seed 820270 --repeats 10
  python bench/power8.py "$data" --out "$out"
done
python bench/audit_power8.py --audit "$out"
~~~

Each of seeds 820270 through 820279 produces nested samples of 100, 200,
300 and 500 training rows, sharing 200 validation and 200 test rows.
Development used training and validation data on permutations in the
810270–810274 range. Permutations reuse observations. RF1 has overlapping
lag windows, so these random holdouts measure interpolation. SARCOS uses
the combined source files, with fresh random row assignments. The paper's
original permutations are unavailable.

## Three fixed comparisons

- **previous** uses the original two [v5 starts](power5.py).
- **secant** uses the two revised starts described below.
- **balanced** uses the same starts as secant and applies a common scalar
  change of coordinates to each pair of factors before optimization.

On SARCOS, start from the two training-only kernel tangents. For each
training center, collect the feature differences D and response differences
Y to the adjacent vertices in the symmetrized training graph. Let B be the
center's initial slopes. Solve ridge regression of Y − DB on D for a
correction C, with ridge equal to the mean squared neighbor distance plus
0.000001. Add C to the local slopes and subtract the center's dot product
with C from the local bias. The initial training prediction at the center
is unchanged, while predictions at query points can change. All seven
outputs share the solve. The kernel is never evaluated at query points.

On RF1, keep the first stabilized secant profile. For the second, start
ridge regression at a persistence prior. The standardized current reading
of each gauge has prior slope equal to that gauge's training target
standard deviation. Other prior entries are zero. The ridge weight is
0.04 times the training size, discounted by 0.01 for the intercept.
Apply the existing stabilized secant correction with residual fraction
0.5. This prior assumes the ordered eight-gauge columns in the RF1 loader.

Both powers start with identical factors per trial. Set the half-power
fusion multiplier to match the initial unit-power graph penalty using
the training graph alone. For the balanced comparison, multiply the
factor by c and divide the loadings by c. Both fusion norms are homogeneous
of degree one. Under either exponent, the same weighted regularizer
becomes c A + B/c, where A is the original factor cost and B is the sum
of loading and matched fusion costs. The positive minimizer is sqrt(B/A)
when both are positive. Otherwise keep c = 1. This leaves all initial
sample coefficients unchanged. It can change subsequent descent steps.

## Interpret the logs

The validation traces are in `*_trials.csv`. Selection finishes before
test predictions are evaluated. The **independent** policy uses the first
validation RMSE minimum separately for each exponent. The **joint** check
selects a single index minimizing mean validation RMSE across powers.
The raw start is chosen by validation separately from fitted candidates.
The fitted model and raw-start control use the same Weber prediction rule.

The offline audit checks coverage, profiles, exponent matching, validation
choices and reused controls. It checks complete objective histories for the
new runs and endpoints for the old runs. It writes `summary.csv` when
missing or checks an existing summary. It does not refit on raw data.
The toy test checks center predictions, held-out label isolation and
rejection of incomplete or mismatched logs.

Each summary row reports held-out RMSE averaged over all ten seeds.
Difference columns subtract the named reference within each seed. The
suffixes `sd`, `wins` and `ties` indicate sample standard deviation,
strict negative differences and exact ties. For `fixed_minus_secant`,
use the secant winner's trial index for both representations to isolate
the scaling change. Standard comparisons allow independent validation
choices per version. The rows are separate experiments, without a
test-based choice across versions. Report all sizes and both exponents.
A lower error than an earlier run does not by itself show improvement
over the raw start or establish a universal advantage for either power.
