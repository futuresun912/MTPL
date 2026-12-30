# MMTPL recovery of sparse piecewise coefficients

[structure16.py](structure16.py) adds a robust warm start and an optional
training step that can fuse local coefficients exactly. This synthetic
experiment extends [the boundary diagnostic](power5.md) to direct group and
feature recovery. It uses a new generator, separate from the published
benchmarks and the [released toy example](../MMTPL/mmtpl_synthetic.m).

## Shared warm start and exact objective checks

Three aligned tasks share observed features. The graph uses the standard
training-only five nearest neighbors and a complete task graph. No region,
true support, group count or true coefficient enters training or selection.

1. Estimate task slopes by ridge regression on differences across the
   undirected sample edges of the shared design. Use ridge 0.5 and unit
   weights initially. For four more solves, weight each edge by the inverse
   of its previous residual norm across tasks, floored at 0.2 before
   inversion. This downweights inconsistent differences near jumps. Set
   task intercepts to mean training residuals and assign the remaining
   residual to each sample's local intercept. The ordinary ridge control
   uses the same residual initialization without differencing.
2. At the common warm pair, set each fusion multiplier to a fraction of
   training response energy divided by its full fusion norm. Fractions
   are 0.15, 0.6, 2.4 and 9.6. Initial fusion costs therefore match across
   powers. Factor and loading penalties are 2 and 0.015. Apply
   [column scaling](half15.md) and fit for up to ten outer iterations
   with two inner steps and initial smoothing 0.02. This is the scaled arm.
3. Starting from each scaled fit, try the ten deciles of local loading
   distances on sample edges. For each cutoff, replace the local loadings
   in each connected component of the short edges by their mean. Keep the
   best strict improvement including the unchanged fit as an option. Then
   try zeroing each column of both factors, smallest effective coefficient
   norm first, accepting only strict improvements. This is the polished arm.

Every proposal is evaluated on the original **full** unsmoothed MMTPL
objective, including task edges and the common half-power normalization.
There is no guarantee of global optimality. Polishing adds up to ten merge
and thirteen deletion proposals per fit. It shares its initial solve with
the scaled arm. Both powers have the same proposal budget. With the bench
directory on the Python path, an existing MMTPL fit can use the training
step independently.

~~~python
from fast_models import fit, parameters
from structure16 import polish

info = {}
theta, history = fit(graph, cfg, diagnostics=info, keep_factors=True)
pair, (merged_loss, final_loss) = polish(graph, info["pair"], cfg)
theta = parameters(graph, *pair)
~~~

## Evaluation

Development used seeds 1600010–1600014. Evaluation uses seeds
1640270–1640289. Each seed generates 600 rows with nested training
prefixes of 100 and 200, validation rows 201–400 and test rows 401–600.
The first coordinate is uniform on [−3, 3]. Its four equal intervals
determine the intercepts (−0.8, 0.4, 1.6, −1.2) times task multipliers
(1, −0.8, 1.2). Eleven Gaussian covariates have standard deviation 0.15.
Three randomly chosen covariates have shared support with independently
signed task slopes of absolute size uniform on [2, 4]. The first coordinate
has no linear slope. Its scale makes graph neighbors informative about
regions. The same designs, coefficients and standard Gaussian draws are
reused at noise levels 0.15 and 0.45. The four conditions are dependent.

For each arm and power select the first minimum validation RMSE. A second
policy chooses a shared fraction minimizing mean validation RMSE across
powers within the arm. Freeze choices before scoring any test outcomes
or hidden structure. Prediction uses the existing Weber rule and averages
per-task RMSE. The ridge and warm controls measure untrained predictors.

Recovery uses the effective personalized coefficients on training rows.
Group equal coefficient vectors **exactly** within task and average the
adjusted Rand indices (ARI) and group counts. Distinct but close estimates
remain separate groups. Feature F1 uses the union of exactly nonzero slopes
across all tasks and rows, excluding the intercept. Relative error divides
the Frobenius norm of coefficient errors by the norm of the true tensor.
These scores are invariant to reciprocal rescaling of the factors.

### Independent validation choices after polishing

Means over 20 paired seeds. Each pair lists p = 1 followed by p = 0.5.

| Train | Noise | ARI | Higher ARI for p = 0.5 | Feature F1 | Test RMSE |
|---:|---:|---:|---:|---:|---:|
| 100 | 0.15 | 0.4378 / 0.8196 | 19 | 0.8643 / 0.8589 | 0.4327 / 0.4417 |
| 100 | 0.45 | 0.5356 / 0.6741 | 16 | 0.6860 / 0.6678 | 0.6395 / 0.6508 |
| 200 | 0.15 | 0.3472 / 0.7078 | 15 | 0.8571 / 0.8571 | 0.4031 / 0.4083 |
| 200 | 0.45 | 0.5956 / 0.6369 | 10 | 0.7199 / 0.6742 | 0.6089 / 0.6245 |

Polishing reduced the exact objective in 638 of 640 fits. The scaled fits
had zero exact-group ARI and lower mean feature F1 in every condition.
The half power improved mean group recovery after polishing, including
under the shared policy, but generally fragmented the four groups into
more than four estimated groups. Feature F1 tied or favored p = 1 and
mean test RMSE favored p = 1 throughout. This experiment only supports a
group recovery advantage under this generator and solver.

## Reproduce offline

Follow the optional single-threaded native build in [SLOPES.md](SLOPES.md)
for the reported run. Python 3.10+, NumPy, SciPy and scikit-learn suffice
for the fallback. No data downloads are required. Start at the repository
root with a fresh output directory.

~~~sh
out=results/structure16
python bench/structure16.py --check
python bench/structure16.py --run --out "$out"
python bench/structure16.py --audit --out "$out"
python bench/structure16.py --replay --out "$out"
~~~

The audit verifies split coverage, matched costs, monotonicity, selection
and metric consistency from trials.csv and tests.csv. It rebuilds summary.csv
with paired half-minus-one differences and sample standard deviations.
In diagnostics.csv, cross is the fraction of local edges across true
regions, ridge and warm are test RMSE, and ratio averages final over
scaled objective across all strengths. Replay additionally refits the first
seed of each condition and compares exact records in the same environment.
