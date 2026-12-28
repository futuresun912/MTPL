# CPU prediction and rank transforms

The optional [prediction kernel](weber.cpp) processes four independent
geometric medians per AVX register. Each lane retains the original
coordinate and neighbor summation orders and stops on its own modified
Weiszfeld criterion. The batch path applies to five-neighbor queries
of width 14 or 17 with differing slopes. Other widths, extra neighbors
at a tied boundary, equal slopes and incomplete groups use the scalar
path. The scalar implementation remains available on other architectures
and with `-DMTPL_SCALAR_WEBER`. Use `-ffp-contract=off` in both builds.

The Python [Gaussian rank transform](mt_search.py) computes stable
within-subject sort orders on the whole block of training columns.
It locates tied runs and converts the run midpoints to Gaussian scores
before interpolating queries with the existing rule. The intercept stays
untouched. Non-double inputs, very large blocks and narrow feature sets
retain the column loop.

## Reproduction

Use the [cached data](DATASETS.md) and the same Python environment and
optional native libraries as [the v10 transfer experiment](TRANSFER.md).
The commands below change only the prediction library and Python revision.
Run from the project root in a fresh output directory.

~~~sh
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
rev=4ed25892193d3e01e32fc7649e1e08acefb0ee5a
mkdir v11_ref
git archive "$rev" bench | tar -x -C v11_ref
for path in v11_ref/bench/weber bench/weber
do
    c++ -std=c++17 -O3 -ffp-contract=off -fPIC -shared "$path.cpp" -o "$path.so"
done
export MTPL_WEBER_LIB="$PWD/bench/weber.so"
out=results/eff
old="$PWD/v11_ref/bench/weber.so"
python bench/check_speed12.py --v11 v11_ref/bench --reference "$old" --out "$out"
nice -n 10 python bench/check_speed12.py --v11 v11_ref/bench --reference "$old" --out "$out" --components
taskset -c 0 python bench/check_speed12.py --v11 v11_ref/bench --reference "$old" --out "$out" --pinned
taskset -c 0 python bench/check_speed12.py --v11 v11_ref/bench --reference "$old" --out "$out" --same-core
python bench/check_speed12.py --audit "$out"
~~~

Use a permitted logical CPU for the two optional Linux affinity repeats.
The `--cache PATH` argument sets the input data directory. Omit `--out`
for synthetic checks only. To compare the pure Python paths, unset the
native library variables and omit both `--reference` and `--out`.

## Measurements

Each version runs in its own Python process. The runner discards one
warm pair and alternates execution order thereafter. It times process CPU
including all validation fits, selections, predictions, metrics, and MTPL
refits. It excludes imports, dataset I/O and communication between workers.
The comparison checks all trial records and selected scores exactly before
writing results. It does not compare unlogged parameters.

* `pairs.csv` covers eight matched seeds starting at 1241010 per case.
  MTPL uses all four [Computer arms](mt_ratings.py). MMTPL uses the
  [grid and Optuna workflow](tune_transfer.py) on Computer and Parkinsons.
  This comparison holds the study design fixed. New experimental arms
  added in later studies have additional cost.
* `component_pairs.csv` uses one fixed split at 1241010. Each pair times
  a batch of eight calls to each version. Prediction uses the first MTPL
  SVD or MMTPL joint profile and fixed validation inputs. The midrank
  benchmark includes stacking the resulting training and query arrays.
  The last arrays in each pair must have identical shapes, dtypes and
  bytes. Repeated batches here measure timing variation on one split.
* `pinned_pairs.csv` is a follow-up check on the first four seeds with
  both workers restricted to the same logical processor.
* `same_core_pairs.csv` repeats all eight seeds per workflow with both
  workers restricted to the same logical processor. This extends the
  four-seed diagnostic. Both affinity measurements reuse the main
  seeds. They are timing repeats, not additional test partitions.

Summary times use the median for each version in seconds. Speedup is the
old median divided by the new median. Wins count strict reductions in
individual paired CPU times. Shared systems, CPU placement and changing
load can affect even process CPU timings. Keep the different measurement
conditions separate. The component tests used lower scheduling priority
for both workers and should only be compared within each component. The offline audit checks the primary logs and any
additional timing sets present.
