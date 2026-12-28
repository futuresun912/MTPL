# Joint-only v12 selection with optional Optuna

The grid and Optuna modes each evaluate 14 profiles of the requested
method. They support [Computer calibration](ratings12.md) for MTPL
and MMTPL, and [Parkinsons](voice12.md) for both MMTPL feature pipelines.
Use the same data cache and optional native libraries as those studies.

~~~sh
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
out=results/tune12
for case in MTPL MMTPL residual metric
do
  python bench/tune12.py "$case" --out "$out"
done
python bench/audit_tune12.py "$out"
python bench/cost12.py results/cost12
python bench/cost12.py results/cost12 --audit
~~~

Append `--cache PATH` to data commands to change the cache location.
Use a new directory per experiment. Select `--mode grid` or `--mode tpe`
for a single trajectory. The offline Optuna audit expects all four
cases in default (both) mode and the same Optuna version as training.
It replays every ask/tell decision using validation logs alone.

The first eight profiles are fixed and evaluated once. Optuna TPE then
chooses a warm template with independent log-scale multipliers between
1/4 and 4 on the factor, fusion and L1 penalties. The fixed grid continues
with its last six profiles. The combined study therefore needs 20
distinct evaluations at most. Both select the first minimum validation
RMSE independently. MTPL refits on the training and validation union,
relearning its four-fold calibration. MMTPL keeps the training fit.
Per-mode test outcomes are reported separately without selecting between
the methods on the test set. The five seeds from 1320270 are a small
diagnostic. The primary studies use the fixed grid throughout.

For Python use `tune12.run(raw, case, seed, modes=('grid',))` with
the untransformed pair returned by `repeated.load`. The result contains
test scores and the validation trace. `select` also accepts a custom
training and validation callback and returns the fitted coefficients
and selected profile. The grid mode does not run the sampler.

## Cost of the additional steps

The [kernel comparison](speed12.md) keeps the fitting workflow fixed.
The separate `cost12.py` experiment measures each revision's own joint
fit using the same current kernels. It also times v12 with all ablations.
Each workflow uses 14 outer profiles. The extra calibration fits are
included. Time is measured with the process CPU clock, excluding data
loading. Run in one process, optionally pinned to one permitted CPU
(e.g. prefix the command with `taskset -c 1` on Linux). Discard the
warm-up then rotate the order across three new seeds from 1330270.

For each revision the joint-only validation values, selection and test
errors must match its corresponding arm inside the v12 experiment.
`cost_ratio` is median v12 joint time divided by median v11 joint time.
`skip_speedup` is median time with the v12 comparisons divided by
median time for the joint fit alone. Three repeats quantify the observed
cost on that host, with limited precision.

## Optional calibration and sparsity settings

Use `--folds 2` on [Computer](ratings13.md) to reduce inner fits or
`--sparse` on [Parkinsons](voice13.md) to apply the loading budget.
Without these flags the original four-fold and dense settings remain
active. The following supplemental comparison reuses the five v12
seeds for a paired grid and TPE check. It is separate from the primary
budgets and ablations. Both variants can also be used with a single
`--mode`. The offline comparison expects both modes.

~~~sh
out=results/tune13
for method in MTPL MMTPL
do
    python bench/tune12.py "$method" --folds 2 --out "$out"
done
for version in residual metric
do
    python bench/tune12.py "$version" --sparse --out "$out"
done
python bench/audit_tune12.py "$out" --variants
~~~

In Python use `run(raw, 'MTPL', seed, folds=2)` or
`run(raw, 'metric', seed, sparse=True)` from `tune12`.

For the tighter Parkinsons budget, use [the compact comparison](voice14.md#optional-optuna-check).
The flag `--compact` is separate from `--sparse`. In Python, pass
`compact=True` to `run` for a voice case. The original dense,
four-fold defaults are unchanged.
