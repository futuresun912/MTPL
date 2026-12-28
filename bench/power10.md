# Center-preserving local updates for small-sample MMTPL

This study tests whether MMTPL can improve on the same strong
[RF1 and SARCOS starts](power9.md). It measures the effect of one extra
training step and the effect of changing the graph exponent separately.
Both powers retain the original task and sample graphs, penalties and
Weber prediction rule. The new step is an experimental solver proposal.

## Reproduce

Use the dependencies and optional CPU libraries from [SLOPES.md](SLOPES.md).
Run from the repository root with a fresh output directory. Append
`--cache PATH` to the fit and replay commands for a local data cache.

~~~sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python bench/audit_power10.py --check
out=results/power/v10
for name in RF1 SARCOS
do
  python bench/power10.py "$name" --out "$out"
done
python bench/audit_power10.py --audit "$out"
python bench/audit_power10.py --replay "$out"
~~~

The default fits both versions on identical splits. Use `--versions v10`
to run just the new pair of schedules. The audit needs both versions.
It compares recorded starting values, validation decisions, objective
histories, controls and coverage. It writes `summary.csv` on the first
run and checks it subsequently. The optional replay refits the first
seed at every size under both versions. Use the same CPU kernels for
the replay because stopping decisions can depend on rounding.
The small artificial-data check exercises test-label isolation,
preservation of center predictions, rejected proposals and damaged logs.

For secondary NMSE and MAE, replay only the frozen, independently
selected models after the main audit. The following commands evaluate
both powers of path, short and anchor, plus the validation-selected
raw start. Use the same libraries and data as the main run. The replay
checks each original RMSE. It does not tune on any secondary metric.

~~~sh
python bench/power_metrics.py RF1 "$out"
python bench/power_metrics.py SARCOS "$out"
python bench/power_metrics.py audit "$out"
~~~

## Local update

Let x be a training row without its bias, and s the corresponding local
slope in prediction units, the elementwise product of the task factor
and local coefficient row. Moving s by u and moving the local bias by
`-x @ u` leaves the prediction at x fixed. Divide each component of the
move by the corresponding nonzero task factor to obtain the update in
coefficient space. Task factors and global coefficients stay fixed
during this proposal. Off-center predictions and the regularizers can
change.

- **RF1** uses a training-graph secant correction from [v8](power8.md)
  applied to each of the two v9 starts. For its slope change d, use
  `u = d - 0.75 * x * (x @ d) / max(x @ x, 1e-15) - 0.125 * s`.
  Reducing the radial component limits the corrective bias needed at
  large inputs. The last term shrinks the existing local slope.
- **SARCOS** computes the norm of the vector `(s, -x @ s)` per training
  row. Cap this norm at each task's 75th percentile by shrinking s
  proportionally and compensating the bias. Large local changes can
  occur in informative regions too, so this may hurt prediction.

Try fractions 1, 1/2 and 1/4 of this direction in order. Accept the
first strict decrease in the original unsmoothed objective at the
target power and penalties. Keep the original factors if none succeeds.
The log records this fraction in `alpha`, with zero denoting no move.
The four trials sharing a start across both strengths and powers reuse
the same direction and edge distances. Smaller steps are computed only
on demand. Each trial still checks its own exact objective.

## Controls and selection

- **direct** and **path** rerun the original [v9 schedules](power9.md)
  on the new splits with their original rate of 1/8.
- **short** runs up to three full-penalty alternating steps, each with
  two inner steps, using a rate of 1/16 on RF1 and 1/8 on SARCOS.
- **anchor** adds the local update before exactly the same short solve.
  Compare against short to isolate this extra work. Compute costs may
  differ. The fit need not be converged.

Each schedule crosses the same two v9 starts with strengths 1/64 and
1/4. For both powers the initial fusion penalty equals strength times
the centered training response energy, measured **before** the proposal.
No penalty is renormalized following the move. For the primary
`independent` policy each power selects the first minimum validation
RMSE among its four fits. The `joint` diagnostic selects a shared trial
by average validation RMSE. All choices precede test prediction.
There is no selection across schedules.

Each summary difference subtracts the named reference. `own` evaluates
the exact raw start of the selected fit. `start` selects the better of
the two raw starts by validation alone. Wins count strictly lower test
RMSE. The sample standard deviations use ddof = 1. Under the joint
policy, short and long edge diagnostics count splits with respectively
smaller and larger final-to-initial length ratios for p = 1/2 relative
to p = 1, using the bottom and top quartiles of positive initial local
edge lengths. Assess prediction separately from these ratios.

## Scope

Development used training and validation data from seeds 1010270–1010277.
The fixed evaluation uses seeds 1030270–1030289. Each seed reserves 200
test and 200 validation rows, with nested training prefixes of 100, 200,
300 and 500 shared rows. Metrics use the mean of task RMSEs. The
[split assumptions](HALF_PAIR.md) apply here. Random RF1 rows can have
overlapping lag histories. SARCOS combines the source files. Interpret
these results as interpolation. Training sizes share the same test
rows within a seed and repeated permutations reuse observations.

## RF1 follow-up

After observing a secondary NMSE increase in the main RF1 study, we
added a separate stability experiment with p = 1. On each training
fold, skip the local proposal on gauges whose response standard
deviation is below one eighth of the median or whose largest absolute
centered observation exceeds eight standard deviations. Multiply the
other directions by `min(1, n / (4 * d))`, where d is the number of
input columns excluding the intercept (64 RF1 inputs).
The original observations still enter the ridge fit, optimization and
metrics. Use the same objective check as anchor.

The follow-up uses 20 fresh permutations, 1100270–1100289. It compares
guard, anchor, path and the raw start on identical splits. Each fit
selects independently by validation RMSE, keeping the original four
candidate budget per schedule and two candidates for the raw start.
The held-out NMSE and MAE remain secondary. Do not combine these test
rows with the first study or substitute one schedule after scoring.

~~~sh
for n in 100 200 300 500
do
  python bench/river10.py "$n" results/river
done
python bench/river10.py audit results/river
~~~
