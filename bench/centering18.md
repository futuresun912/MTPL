# What can the task loadings identify?

[centering18.py](centering18.py) finds a lower-cost decomposition at
fixed sample coefficients. [ratings18.py](ratings18.py) tests it on
Computer and separates the effect of changing the starting decomposition
from that of changing the step size. These are optional Python extensions.

## After fitting

Keep the fitted pair and supply the same training graph and penalties.
The function accepts a full MTPL or MMTPL model, including MMTPL at
power 0.5. Use the original graph with no active edge restriction.
For a local-only or task-only ablation, leave its factors untouched.

~~~python
from fast_models import fit
from centering18 import recenter

details = {}
theta, history = fit(g, cfg, diagnostics=details, keep_factors=True)
pair, stats = recenter(g, cfg, details['pair'])
~~~

A change of decomposition can reduce the objective or change the number
of zeros without changing predictions. For attribution and prediction,
use the combined sample coefficients. Keep theta for exact query parity.
The routine works on copies and checks the true loss and numerical
agreement of both loading sums and effective coefficients. If the proposed
loss increases or the agreement check fails it keeps the original pair.

## Conditional optimality

Write the loading for task t as u_t and the local correction for its
sample i as v_ti. Fix the factors and every sum z_ti = u_t + v_ti.
Any choice of u_t with v_ti = z_ti − u_t preserves the fitted coefficient
and every within-task edge difference. This requires a graph with no
task-to-sample edges or cross-task sample edges. For the loading L1
coefficient λ, the contribution of task t is

    L_t(u) = λ (‖u‖₁ + Σ_i ‖z_ti − u‖₁).

MTPL has no task edges. Minimize each coordinate independently using
the median of that task's sums and one zero. Choose the point nearest
zero in any median interval. This tie rule uses the resulting task
loading, independently of its starting value.

For MMTPL consider the complete graph on T task nodes, with T ≥ 2.
Let d denote the loading width, n_max the largest training count, γ the
fusion coefficient and w_min the smallest undirected task edge weight
as stored in Graph.w. The following sufficient margin uses the directed
power convention in the Python solver.

    C = λ (1 + n_max) √d
    margin = γ b − 2 C / T
    b = w_min for p = 1
    b = 2 w_min for p = 0.5

Each L_t is C-Lipschitz in Euclidean norm. With m the average task
loading, the triangle inequality gives

    Σ_t ‖u_t − m‖₂ ≤ (2/T) Σ_(s<t) ‖u_s − u_t‖₂.

Moving all tasks to m can increase their combined L1 cost by at most
the right side times C. Eliminating the task edges saves at least
γ b times the sum of pairwise distances. For p = 0.5, separate the
sum of square roots into sample contributions A and task contributions
B. The reduction (A+B)² − A² is at least the sum of the squared task
contributions, where each squared term is 2 w_st ‖u_s − u_t‖₂.
All sample contributions remain fixed.

A nonnegative margin certifies that consensus minimizes the cost over
translations when the common loading is chosen by pooled coordinate
medians of the sums and T zeros. A strictly positive margin forces
consensus at any such minimum. The common value can still have a
median interval. A single task has no task edge and uses its own
median. For a negative margin the implementation checks the consensus
candidate against the input and makes no optimality claim.

This result concerns only the indicated translation freedom. Task
factors can differ even under identical task loadings. The check does
not establish uniqueness of the full factorization, optimality of a
nonconvex fit, or the usefulness of a particular task graph. For
example, two different feature factors can multiply the same loading
to give different task effects. Folding a common loading into local
rows also preserves predictions, while changing regularization.

## Computer benchmark

Use the short [v17 continuation](sharing17.md) as the reference. Each
method selects the same winner from the fourteen profiles using validation
RMSE. MTPL trains on 60%, validates on 20% and refits on the union.
MMTPL trains on 70%, validates on 20% and retains its original training
fit. Evaluate paired changes within each method. The main seeds are
1810270 through 1810289. Development used training and validation only on
1800000 through 1800005, comparing rates 1/16, 1/4, 1/2 and 1, centering
and global scaling. Keep the original fourteen-profile calibration fixed.

Each continuation permits up to two outer iterations. Local and joint
updates start with the same effective sample coefficients. The local
arm folds the task rows into sample rows and freezes the task rows at
zero. All arms keep the previously learned factors at entry.

| Arm | Initial decomposition | Step fraction |
|---|---|---|
| v17 | Original | MTPL 1/16, MMTPL 1/4 |
| local | Centered then folded | MTPL 1/16, MMTPL 1/2 |
| joint | Centered | MTPL 1/16, MMTPL 1/2 |
| rate_only | Original | MMTPL 1/2 |
| center_only | Centered | MMTPL 1/4 |
| no_edges | Centered, task edges disabled only in continuation | MMTPL 1/2 |

Centering after a fit is only a diagnostic. Centering before additional
iterations can change their trajectory. The primary score is RMSE.
Per-task NMSE omits only test variances at most 1e-15. The pooled ratio
includes every task's squared error. Repeated splits reuse ratings.

## Reproduce

Use [the data guide](DATASETS.md), the native [v17 libraries](speed17.md)
and [Computer posterior library](ratings15.md) for exact replay. All
commands run from the repository root. The check needs no data. The
audit validates coverage, selected trials, loss histories, centering
diagnostics and paired summaries. Replay additionally refits the first
split of each method and compares every record.

~~~sh
out=results/ratings18
python bench/ratings18.py --check
python bench/ratings18.py --run MTPL --out "$out"
python bench/ratings18.py --run MMTPL --out "$out"
python bench/ratings18.py --summarize --out "$out"
python bench/ratings18.py --audit --out "$out"
python bench/ratings18.py --replay --out "$out"
~~~

For routine training, call ratings18.train(method, x, y, val, truth).
It returns the fold, a dictionary with the joint coefficients and
the training trace. For full controls set controls=True. Use
ratings11.evaluate on separate test rows as in ratings18.score.

## Observations

Twenty paired Computer splits gave the following mean errors. The v17
reference is the fixed-penalty continuation. Lower is better.

| Method | Arm | RMSE | NMSE | MAE |
|---|---|---:|---:|---:|
| MTPL | v17 | 1.579309 | 1.180866 | 1.331653 |
| MTPL | local | 1.579824 | 1.178243 | 1.332496 |
| MTPL | joint | 1.579305 | 1.180906 | 1.331643 |
| MMTPL | v17 | 1.481931 | 1.816262 | 1.323047 |
| MMTPL | local | 1.483138 | 1.818871 | 1.324166 |
| MMTPL | joint | 1.480776 | 1.823854 | 1.321386 |
| MMTPL | rate_only | 1.480772 | 1.823861 | 1.321384 |
| MMTPL | center_only | 1.481934 | 1.816258 | 1.323048 |
| MMTPL | no_edges | 1.480776 | 1.823855 | 1.321386 |

Joint continuation beat its local control on RMSE in 16/20 MTPL
splits and 18/20 MMTPL splits. Against the previous joint fit the
figures were 10/20 and 14/20. The MTPL change was negligible. For
MMTPL changing the step alone reproduced nearly all the observed gain.
Removing task edges from the continuation made very little difference.
Mean NMSE increased for both. On MMTPL, with just two test ratings per
student, the pooled ratio fell from 0.529882 to 0.529402. This ratio
weights the students differently from mean per-student NMSE.

All 20 MMTPL splits satisfied the strict sufficient margin. Applying
only the transformation to the v17 solution reduced the objective by
9.113% on average for MMTPL and 0.041% for MTPL, with maximum absolute
sample coefficient changes below 1e-15. These are changes in the
penalty at fixed predictions. The observed near-tie of the two joint
fits with and without the final task edges does not isolate the role
of those edges earlier in training.
