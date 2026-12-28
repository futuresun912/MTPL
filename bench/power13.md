# Does the preferred MMTPL graph exponent depend on the validation sample?

This study uses RF1 and SARCOS to check the small-sample comparison
in Table 4 of Wang, Fei and Sun (Pattern Recognition, 2025). It tests
p = 1 against p = 1/2, then asks whether choosing the exponent with
validation RMSE improves prediction. Both use the MMTPL graph and
solver. The conference MTPL model has no exponent parameter.

## Reproduce

Use the [Python environment](SLOPES.md) and [data cache](DATASETS.md).
Append `--cache PATH` to training and replay for a different cache.
Use the same numerical libraries during training and replay. Begin in
the repository root with a new output directory.

~~~sh
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
out=results/power/v13
python bench/power13_audit.py --check
python bench/power13.py SARCOS --out "$out"
python bench/power13.py RF1 --out "$out"
python bench/power13_audit.py --audit "$out"
python bench/power13_audit.py --replay "$out"
~~~

Only the eight fits for the [v11](power11.md) exponent comparison are
optimized per training split. Both powers start at each of two
training-only priors and use strengths 1/64 and 1/4. Each graph
coefficient scales its initial fusion penalty to the corresponding
strength times the centered training response energy. The original
objective checks each guarded RF1 or projected SARCOS proposal and up
to three alternating steps. These caps do not imply convergence.
The main runner omits the earlier v10 and continuation solves.

## Validation and testing

- For each seed from 1340270 to 1340289, reserve the first 200 rows in
  a random permutation for testing and the next 200 for validation.
  Nested training prefixes use 100, 200, 300 and 500 of the remaining
  rows, common to all tasks. Input transforms and centering use training
  data alone.
- Keep each trained model fixed. Reuse its predictions on 200 validation
  inputs to score prefixes of 50, 100 and 200, using only labels of the
  corresponding prefix. Standardization, graph construction and training
  are identical across budgets. This uses 1,280 fitted candidates over
  both datasets, compared with 3,840 if training were repeated for every
  validation size. Prediction and preprocessing also have costs.
- The primary policy is `independent` with 200 validation rows.
  Each exponent selects the first of four candidates minimizing its
  validation RMSE. The raw start is selected separately from two
  priors. The `joint` diagnostic fixes one trial for both exponents
  by the lowest average validation RMSE.
- The `auto` option compares the independent validation winners before
  any tests are scored. It prefers p = 1 on exact ties. It has access
  to eight trials, twice the budget of a single exponent. Reuse the
  selected predictions for identical choices across policies and budgets.
  Never choose the validation budget on held-out performance.
- Scores use the first four training sizes and fixed 200 test rows of
  Table 4. The 20 permutations, explicit validation budgets, warm
  starts and shortened solver are additional protocol choices. The
  paper's exact permutations are unavailable. SARCOS pools its source
  files, and RF1 lag histories may overlap across rows. These checks
  concern interpolation. Nested splits and repeated permutations reuse
  observations, so counts describe sensitivity within the datasets.

## Outputs and checks

Each dataset has a validation-only `*_trials.csv` and a separate
CSV for frozen test choices. Test RMSE is the average of the task
RMSEs. MAE and NMSE are secondary. In `summary.csv`:

- `p05_minus_p1` is the mean paired error difference. Negative values
  favor p = 1/2. Standard deviations use one degree of freedom and
  wins require a strict decrease.
- `auto_half` counts selections of p = 1/2. `changed_auto` counts
  exponent switches relative to 200 validation rows on the same seed.
  `changed_p1` and `changed_p05` count trial index changes at a fixed
  exponent. The automatic comparison only applies to independent fits.
- Under the common trial, `short_expected` counts cases where p = 1/2
  produces a smaller final-to-initial length ratio than p = 1 on the
  shortest quartile of initially positive local edges. `long_expected`
  counts a larger ratio on the longest quartile. These relative contrasts
  do not establish exact group recovery or better predictive accuracy.

The per-seed table `seed_deltas.csv` averages the four nested training
sizes before comparing errors. The offline audit reconstructs all
decisions from validation values, checks the candidate grid, objective
histories, split coverage and reused scores, and builds or verifies both
tables. Replay refits the first seed of every dataset and size and
compares the 200-row selections, trajectories and errors with the v11
runner. The small check also perturbs test responses and unused validation
labels, checks tie handling and rejects inconsistent logs.
