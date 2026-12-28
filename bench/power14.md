# Task-specific starts and validation checkpoints for MMTPL

This optional experiment revisits the [small-sample study](power13.md).
It asks whether one joint model can start from different priors for
different tasks, and whether going deeper helps a fixed graph exponent.
It keeps the original graph, training loss, exact penalties, feature
dimensions and geometric median predictor. Task-specific prior selection
and checkpoint selection are post-publication extensions.

## Run

Use the [data cache](DATASETS.md) and [Python setup](SLOPES.md). Use
matching numerical libraries for training and exact replay. The offline
audit needs the Python dependencies but no data or compiled libraries.

~~~sh
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
out=results/power/v14
python bench/power14.py --check
python bench/power14.py --run RF1 --out "$out"
python bench/power14.py --run SARCOS --out "$out"
python bench/power14.py --audit --out "$out"
python bench/power14.py --replay --out "$out"
~~~

Start with a fresh output folder. Use --cache PATH to change the data
location. To run only the new search from Python, pass the training
graph, validation inputs, validation labels, training means and dataset
name to power14.train. It returns the trial log and a dictionary.
The selected entry at (power, 'selected') contains the checkpoint name,
short trial index (-1 for a raw start), validation RMSE and coefficients.

## Choices frozen before testing

Use 20 permutations from seed 1440270. Each fixes 200 test rows and 200
validation rows, with nested training sizes 100, 200, 300 and 500. The
same permutations and graph go to both versions. Development used
training and validation scores on 14390xx seeds. Repeated splits reuse
examples, SARCOS pools source files and RF1 lag histories can overlap.
Scores describe interpolation and cannot establish forecasting accuracy.

* The v13 reference runs the original training and decision functions.
  The comparison uses independent selections at 200 validation rows.
* For v14, compute the original two training priors and add one more.
  SARCOS uses a corrected tangent fit with width 4 and ridge 0.025 on
  the kernel. RF1 uses ridge 0.025 times the training size, with a lag
  prior below 256 rows or a difference prior otherwise.
* Select the first lowest validation RMSE for each task separately.
  Copy the entire task block, including its factor and all local rows.
  This defines a single pair of factors for the full joint graph. Both
  powers start at precisely this pair. The NumPy predictor uses a shared
  stopping test across tasks, so rescore the assembled start directly.
* The two short trials per exponent match the initial fusion penalty
  to 1/64 or 1/4 of the centered response energy. Apply the v13 guarded
  RF1 or projected SARCOS move and up to three alternating iterations.
  Promote the lowest validation RMSE per exponent, preferring the weaker
  penalty on ties. Continue from those exact factors for up to six more
  iterations. Restart smoothing at one quarter of its initial value and
  use a step fraction of 0.25. The unsmoothed target controls acceptance.
  The relative stopping rule can stop either stage early. Neither the
  step limit nor a decreasing objective guarantees convergence.
* For each power, compare the assembled start, short winner and its
  continuation on mean task validation RMSE. Prefer the earliest stage
  on ties. Keep both powers separate. All test evaluations follow these
  decisions. The same validation labels help select task priors,
  strengths and checkpoints. This flexibility can overfit validation.

## Cost and interpretation

The two versions each allow 12 alternating iterations per power, plus
initial proposals. v13 uses four short trials. v14 uses two short trials
and one continuation. Both make ten full validation prediction calls
over the two powers, but v14 uses more adaptive validation choices.
CPU time includes initialization, fitting, validation and selection.
v13 also computes its 50- and 100-row summaries using cached predictions.
Timing excludes data loading, splitting, test inference and file I/O.
The runners alternate order by seed, after warm-up. Concurrent workers
can affect timings. Compare paired medians on the same host.

In summary.csv, original_start is the best whole-profile v13 prior,
start is the assembled v14 prior, early compares start and short, and
selected also considers extended. The three stage columns report fixed
checkpoints. Delta is selected minus v13, and wins count strict decreases.
For an exponent comparison use vs_other and tied_other. A selected start
has received no exponent-dependent update. Compare short and extended
separately to isolate the effect of fitting. Mean objective ratio uses
the promoted short trial as denominator, including when its continuation
loses on validation. Do not compare raw objectives across penalties.

The audit verifies split coverage, task and checkpoint decisions, paired
penalty normalization, monotonic histories, repeated scores and v13 logs.
Replay independently retrains the first seed at every size for each
dataset and checks all records except timing. The small test covers v13
parity, changed test labels, ties and corrupted records.

## Short runs on new splits

The continuation in the main study lowered the promoted training
objective in every run but raised mean test RMSE relative to the short
fit in all 16 dataset, size and exponent combinations. This observation
motivated a separate study on seeds 1460270 through 1460279. It changes
both the prior selection and the iteration budget. It cannot establish
which of those changes caused an accuracy difference.

Use the same data and numerical environment as above.

~~~sh
out=results/power/fast14
python bench/power14_fast.py --out "$out"
python bench/power14_fast.py --audit --out "$out"
python bench/power14_fast.py --replay --out "$out"
~~~

Use `--size 100`, 200, 300 or 500 for separate processes writing
distinct files. Timing covers both exponents together, alternating
order by seed. It excludes final test predictions. The two summary
rows for different exponents of the same size repeat the same times.
The audit checks both validation minima, allowed starting choices,
objective histories and the summaries. Replay recomputes the first
seed of every dataset and size, including the prior choice.

For an individual fit call `train(g, val, truth, means, name,
short_only=True, conservative=True)` from power14. It returns the
two short winners in `chosen[p, 'short']`. Use just `short_only=True`
to skip continuation while preserving the original task selection.
The conservative option starts with the prior having the lowest
average validation RMSE over tasks. For each task, switch to its own
best prior only if the mean reduction in squared error exceeds the
sample standard deviation of the paired reductions divided by the
square root of the validation size. This is a shrinkage heuristic.
It has no inferential guarantee, especially on overlapping RF1 rows.
It uses only validation labels, with ties retaining the common prior.

Only two fits of at most three alternating iterations are now performed
per exponent. The full v13 comparison uses four such fits per exponent.
Both exponent choices remain separate. Use fresh splits when making
decisions informed by these follow-up results.
