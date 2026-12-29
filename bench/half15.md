# Matched MMTPL graph exponents with column scaling

This optional experiment extends [column scaling](factor_scale.md) to the
MMTPL quasi-norm. It tests optimization and generalization separately.
The scale operation preserves every personalized coefficient. Only the
subsequent training steps can change predictions beyond roundoff.

## Bound

For each undirected edge e let d_e be the norm of the loading difference
and w_e be the combined directed weight. Write F for the exact fusion
penalty without its multiplier. Assign each edge a mass m_e as follows.

* For p = 1 use w_e d_e.
* For p = 1/2 use s_e times the sum of all s, where
  s_e = sqrt(2 w_e d_e). Include task and sample edges in the same sum.

The masses sum to F. Multiply factor column j by a positive c_j and
divide the corresponding loading column by c_j. For each nonzero edge
the ratio r_e of new to old squared length is the sum of 1/c_j² weighted
by squared components of the old unit edge vector. Zero edges stay zero.

For F > 0 let E be the average weighted by m_e/F. The fusion ratio is
E[sqrt(r)] for p = 1 and E[r^(1/4)]² for p = 1/2. Both are bounded by
sqrt(E[r]) by concavity, then by (1 + E[r])/2. Equality holds at c = 1.
Therefore the existing separable cubic solve applies to both powers,
with each edge mass distributed across columns by the same squared unit
components. If F = 0 all fusion contributions vanish. The implementation
checks the original objective and personalized coefficients before
acceptance. No centering or changes to the graph, loss or penalties are
required. The bound does not imply convergence to a global optimum.

## Use the scale step independently

With the bench directory on the Python search path, supply a full MMTPL
training graph, the existing factor and loading matrices, and final
penalties. This function has no validation or test inputs. Use the same
graph exponent and penalties when continuing the fit.

~~~python
from half15 import rescale
from fast_models import fit

pair = rescale(graph, a, b, cfg)
theta, history = fit(graph, cfg, initial_pair=pair)
~~~

The returned history starts at the scaled pair. The experiment also logs
the original warm objective and the matched unscaled history. To compute
the effect of scaling alone, compare the first elements of the two
histories within the same dataset, split, exponent and strength.

## Paired experiment

Start with [v14](power14.md) task-specific priors, the same training
graph and matched initial fusion costs. For each power and each of the
two strengths, apply the original guarded or projected proposal. Then
compare the original short fit with column scaling followed by the same
short fit. Both use up to three alternating updates. Scaling adds work
and no validation calls per candidate. Both powers get the same budget
within each arm. There is no choice to return the raw start.

The primary policy selects the first minimum validation RMSE separately
for each arm and power. A sensitivity check forces both powers in an
arm to use the same strength by minimizing mean validation RMSE. Freeze
both policies before evaluating test predictions. Development used
validation scores on seeds 1501100–1501104. The evaluation uses seeds
1530270–1530289 with nested training sizes 100 and 200, plus 200
validation and 200 test rows. SARCOS pools both GPML files. RF1 lag
windows can overlap. Splits reuse observations and describe interpolation.

In summary.csv, short denotes the v14 short baseline. Delta and wins
compare scaled against short. The vs_other and ties fields compare the
two scaled powers on the same splits. The diff_sd field is the sample
standard deviation of those paired exponent differences. The separate
objectives.csv averages scaled/short loss ratios over both strengths
before alternating updates and after fitting. Compare only within a
power and strength. Smaller training losses need not imply lower test
errors, and a lower penalty due to scaling alone says nothing about
which edges were fused.

## Reproduce

Use [the data guide](DATASETS.md) and the single-threaded environment
and optional native libraries in [SLOPES.md](SLOPES.md). Start at the
repository root with an empty output directory.

~~~sh
out=results/half15
python bench/half15.py --check
python bench/half15.py --run RF1 --out "$out"
python bench/half15.py --run SARCOS --out "$out"
python bench/half15.py --audit --out "$out"
python bench/half15.py --replay --out "$out"
~~~

The offline audit verifies split coverage, warm decisions, matching,
loss trajectories, validation choices and summaries. Replay additionally
refits the first seed for every dataset and size and checks exact records
using the same numerical environment. Use --cache PATH for a custom cache.
