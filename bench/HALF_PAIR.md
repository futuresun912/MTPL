# Small-sample MMTPL and the graph exponent

This sensitivity study follows the training sizes and 200 test rows per task in PR Table 4. The original permutations are unavailable. The study adds an explicit 200-row validation set, shared warm starts and short alternating solves. It keeps the full MMTPL feature dimension and uses the same Weber prediction rule for both powers.

## Reproduce the paired runs

Use the [Python dependencies and optional Weber kernel](TUNING.md) from the repository root. Each run needs a fresh output folder or unused dataset and seed combination. The C++ large-update kernel is unnecessary for these sizes.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python bench/test_half_pair.py
for name in SARCOS RF1
do
  python bench/half_pair.py "$name" --out results/half
  python bench/half_pair.py "$name" --out results/half/long --seed 110270 \
    --sizes 100 200 300 500 --outer 16 --inner 3 --edges
done
python bench/audit_half.py results/half
python bench/audit_half.py results/half/long --seed 110270 --sizes 100 200 300 500
```

For signed errors relative to the paper, append `--reference results/pr_table4.csv` to the audit commands using the [optional reference schema](../results/README.md). The fitting script never reads paper values. Each audit verifies expected coverage, objective endpoints, initialization parity and the selected candidate for both policies. It writes `half_summary.csv` in the audited directory.

## What changes with the exponent

For an undirected training edge with combined weight `w`, each of its two directed weights is `w/2`. With distance `d` between its coefficient vectors, Eq. (8) sums `w*d`. Eq. (12) at p=1/2 squares the sum of `sqrt(2*w*d)` over the entire graph, including task edges. The reweighting step uses the same common normalization across tasks. The solver smooths the distances in this step and checks descent with the exact unsmoothed objective. The two graphs share neighbor indices and storage.

The exponent changes the scale of the regularizer. For each pair of candidates multiply the half-power coefficient by the ratio of the p=1 and p=1/2 penalties evaluated at the same training initialization. Each pair starts from equal total objectives, and each actual graph coefficient is logged in `fusion`.

## Selection and diagnostics

- Use [the shared inputs](DATASETS.md) for SARCOS (48,933 rows) and RF1 (9,125 rows). One random permutation per seed covers all tasks. Reserve the first 200 rows for testing and the next 200 for validation. The remaining prefix of each required length supplies nested training samples. Standardization and target offsets use training rows only. RF1 also uses the training input quantile clipping in `large.py`. Its random holdouts have overlapping lag histories.
- Each power has four candidates. They cross two training-only starts (stabilized residual slopes and RBF tangents) with two nominal graph coefficients (1/16 and 1). Both powers receive identical A and B penalties and iteration limits. A fixed grid makes the exponent comparison reproducible. The starts alone use the same prediction rule when scored as a control.
- The main study uses seeds 100270–100279, up to four outer steps and two inner steps. The sensitivity study uses seeds 110270–110279, up to 16 outer and three inner steps. Since the seeds change, the difference between studies includes partition effects. Neither budget establishes convergence.
- `independent` selects the first minimum validation RMSE separately for each power. `joint` selects one common trial by the mean validation RMSE of both powers. Both policies freeze before testing. Trial logs omit test scores. The selected rows include the start-only RMSE of the corresponding model. The two policies reuse fits and test examples.
- `--edges` tracks lengths between local rows of B in the lowest and highest quartiles of their strictly positive initial lengths. Each ratio is the sum of final distances divided by the sum of initial distances for that subset. Lower short-edge ratios and higher long-edge ratios for p=1/2 would support selective shrinkage. Compare these under `joint` so the starting edges match. These ratios do not measure exact recovery or prove a prediction advantage.
- A negative paired difference favors p=1/2. Repetitions share the same source data and sample sizes share test rows within each seed. Win counts and sample standard deviations describe sensitivity. Treating all sizes, policies and seeds as independent replicates would overstate precision.
