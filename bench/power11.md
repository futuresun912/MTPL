# MMTPL fusion powers and out-of-sample error

The experiment compares p = 1 and p = 1/2 on RF1 and SARCOS at the
seven training sizes of journal Table 4. It separates graph behavior
from prediction. There is no comparison to the MTPL conference solver,
which has a different parameterization and no such exponent.

## Reproduce

Use the [data cache](DATASETS.md) and the Python environment from
[SLOPES.md](SLOPES.md). The optional native libraries must be configured
the same way for training and replay. The small tests and offline audit
also work without them.

~~~sh
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
out=results/power/v11
python bench/audit_power11.py --check
for data in SARCOS RF1
do
  python bench/power11.py "$data" --sizes 100 200 300 500 800 1200 1800 --out "$out"
done
python bench/audit_power11.py --audit "$out"
python bench/audit_power11.py --replay "$out"
~~~

Append `--cache PATH` to training and replay to use a prepared cache.
The default training sizes, when omitting `--sizes`, are the first four.
Use a fresh folder. Individual size files can be produced in parallel.
Audit after all requested files are present. The offline audit verifies
the small block and, if any large file exists, all six large cases. It
checks the recorded candidate grids, initial objective matching, exact
objective histories, both policies and the selected test records. It
writes the summaries once, then verifies them on subsequent runs. The
optional replay refits the first seed of each case, including validation
and both test policies.

## Matched experiment

- The small block uses seeds 1160270 through 1160289. The larger block
  uses the first ten of those seeds. Development on training and
  validation rows used the 1120010, 1120020, 1120030 and 1120090 series.
- Each seed reserves 200 shared test rows and 200 validation rows. The
  remaining permutation gives nested training prefixes. All responses
  share the same design. RF1 input tails are bounded using training
  quantiles as in the [previous protocol](power10.md). The original
  response values enter the loss and each reported metric.
- Both powers get two initializations crossed with the same two fusion
  strengths, 1/64 and 1/4. At a common start, the fusion coefficient
  for each power equals strength times centered training response
  energy divided by that power's graph norm. This equalizes the
  initial graph penalty, with different subsequent gradients.
- Within each schedule the primary policy, `independent`, takes the
  first minimum validation RMSE for each power. The diagnostic
  `joint` selects one index by the mean validation RMSE of both
  powers. Raw starts also have their own validation choice. All
  choices are frozen before scoring test rows. There is no
  selection across schedules or training sizes.
- Every v10 or v11 proposal uses the exact unsmoothed objective to
  accept the first strict decrease at step 1, 1/2 or 1/4. On failure
  the starting pair is retained. Up to three alternating updates
  follow with two inner steps each. The step fractions for the
  alternating updates are 1/16 on RF1 and 1/8 on SARCOS. The loss,
  graph and prediction rule are unchanged. Proposals and their
  distances are shared lazily across the two strengths. The RF1
  direction and v10 SARCOS direction also share this work across
  powers. The SARCOS projected step depends on the exponent.

## RF1

The v10 arm uses the [guarded secant correction](power10.md) for both
powers. The earlier RF1 stability experiment used that guard for p = 1.
Here both powers get the same guarded proposal. v11 changes one of the
two starting priors. When there are fewer than 256 training rows, keep
the lag prior and replace the generic ridge prior. For larger folds
keep generic ridge and replace the lag prior. The two arms reuse exact
fits for the unchanged prior.

The replacement ridge is centered on the current reading of the same
gauge, scaled by its training response standard deviation. Represent the
deviation in a basis of the current eight readings and differences of
adjacent lag blocks, most recent first. Scale difference block j by
`2 * 0.5**(j-1)` for j = 1 through 7. Scale the constant by 10. The
ridge penalty is 0.025 times the training size below 256 and 0.125 times
the size otherwise. Map the fitted prior back to the original input
coordinates before initializing local slopes. This only changes the
regularization of the starting regression. The graph still uses the
same standardized input rows. Unchanged raw starts and validation
winners may tie exactly across arms.

## SARCOS

All three arms start at the [same corrected training tangents](power9.md).
The `path` control uses v9 continuation with two warm and two target
iterations. The v10 arm caps local slope energy as in the previous
small-sample study. v11 instead takes a graph step which preserves each
training center's fitted value. For the current power form the smoothed
Laplacian L at the starting pair A and B, with unit multiplier and
smoothing 0.05. At each local row i form

~~~text
u_i = -(L B)_i / L_ii
z_i = x_i .* A_task(i)
d_i = (3/16) * (u_i - z_i * dot(z_i, u_i) / dot(z_i, z_i))
~~~

The positive denominators have a numerical floor of 1e-15. Orthogonality
to z keeps the prediction at the training center fixed for every
backtracking fraction. Distances, penalties and predictions between
training centers can change. The objective safeguard applies to the
full update. This additional solver proposal was developed after the
paper and does not guarantee improved generalization.

## Reading the output

Each size has a validation-only trials CSV and a separate list of chosen
models with held-out errors. In `summary.csv`, `mean` and `sd` refer to
the named metric and the latter uses one degree of freedom. The
`start` column is the separately selected raw start. The `own` column
uses the raw start of the chosen fit. The `v10` and `path` references
use the same power and selection policy. Wins always count strict
decreases. Power differences and paired win counts repeat across the
two power rows. A negative `p05_minus_p1` favors p = 1/2.

On the common profile only, `short_expected` counts seeds for which
p = 1/2 leaves a smaller final-to-initial length ratio than p = 1 in
the shortest quartile of positive initial local edges. `long_expected`
counts a larger ratio on the longest quartile. These are diagnostics
for grouping. A favorable edge comparison need not improve prediction.

In `seed_deltas.csv` each line compares one seed's averages across the
four small training sizes. Sizes reuse the same held-out rows, and
different random splits may share observations. Treat all paired
counts as descriptive. RF1 lag histories can overlap across the split.
SARCOS uses the combined source files. These trials measure interpolation
and cannot reproduce the original paper's unavailable random indices.
