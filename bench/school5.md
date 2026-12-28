# MTPL on School with a structured warm start

The [earlier School study](MT_SEARCH.md) allows every slope to vary
between schools in the starting regression. Here, a 28-dimensional
coefficient vector is common to all schools. Only seven coordinates have
school-specific deviations at initialization. This restriction disappears
before the first MTPL step. All 27 observed columns, the bias, rank 3,
the original MTPL objective and the Weber predictor remain in use.

## Coefficients

Let X denote each school's standardized training design with a final
constant. Z is the subset of X with one-based columns 1–3, 8–10 and 28.
Initialize by minimizing

$$
\sum_t \|y_t-X_t b-Z_t u_t\|^2
+ 0.01 \|b\|^2 + \sum_t u_t^\top D u_t.
$$

The diagonal entries of D are constant within each of the two indicator
groups. The bias has its own penalty. Eight fixed proposals cross
{256, 512}, {128, 256} and {8, 16}, respectively. The trial logs call
these `ridge`, `arg` and `reg`. The implementation caches training
moments and eliminates one seven-dimensional system per school before
solving the shared system. A dense reference solve is checked on toy data.

For robustness to skew, adjust the fitted location by 3/8 of the pooled
training residual median in each category of columns 8–10. Project these
offsets onto the three standardized columns and the intercept. The 15
rows with no active raw indicator have a separate zero offset. Fit these
adjustments only on fitting observations. A small fraction of the remaining
residual enters the same local start as in `mt_search.py`.

The ranges and adjustment are exploratory choices informed by validation
on seeds 160270–160279. The earlier 30 random partitions and the additional
10 partitions all sample the same [School data](DATASETS.md). Report the
two sets separately. Gains can reflect both the initializer and the changed
search trajectory. Check the unoptimized `pre_rmse` alongside the final fit.
The comparison does not establish a separate effect for the median adjustment.

## Commands

From the repository root, use the [Python dependencies](TUNING.md) and
optional [prediction](REFINEMENT.md) and [graph](PAIRED.md) libraries.
Use a new output directory. The baseline files for the first experiment can
also be reused from `mt_search.py` if the seeds and settings agree.

~~~sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python bench/school5_test.py
python bench/mt_search.py School --out results/school/replay/base
python bench/school5.py --out results/school/replay
python bench/school5_audit.py results/school/replay
python bench/mt_search.py School --seeds 150270 --out results/school/fresh/base
python bench/school5.py --seeds 150270 --out results/school/fresh
python bench/school5_audit.py results/school/fresh --seeds 150270
~~~

Both studies use a 60/20/20 split with eight fixed proposals and six
Optuna TPE proposals. Each refits the first minimum validation RMSE
configuration on the combined fitting and validation rows. The `--validation-only`
flag skips the test step during exploratory work. The audit checks the
selected configuration, objective descent, trial counts and matching
coverage. In `paired.csv`, negative differences favor the structured
start. Wins are strict and the standard deviations are sample estimates.

## Optional coefficient timing

Run `python bench/school5_test.py --timing results/school/timing.csv`
with the same single-thread settings. On fitting rows from split 150270,
this compares the CPU time for eight different initial vectors per method,
including setup. It discards one warm-up and alternates order over seven
pairs. This is a cost comparison of different initializers. It excludes
graph construction, factorization into MTPL parameters, optimization,
validation and prediction. It does not measure end-to-end acceleration.
