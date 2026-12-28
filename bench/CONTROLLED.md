# Does fitting improve an independently tuned start?

[MTPL and MMTPL](../README.md) retain their distinct objectives and graphs.
This experiment tests two training-only initialization procedures on Computer
and Parkinsons. It uses the batched Python solvers. No MATLAB defaults change.

## Fit and check

Run from the repository root in a fresh directory for results. Install
Python 3.10+, NumPy, SciPy and Optuna. See [data sources](DATASETS.md)
and [optional kernels](fast_factor.md). The scripts accept a prepared cache
via `--cache PATH`. The searches share a seed list, with different split
fractions for each method.

~~~sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python bench/test_rating_prior.py
python bench/test_voice_prior.py
python bench/test_controlled.py

out=results/controlled
for method in MTPL MMTPL
do
  for data in Computer Parkinsons
  do
    python bench/controlled.py "$method" "$data" --out "$out"
  done
done
python bench/audit_controlled.py "$out" --matched-only
~~~

For a quick validation-only run, use a separate output folder and add
`--validation-only --seeds 410010 --repeats 1`. No test metrics are written.
Every main batch has ten consecutive seeds. The first four start at 60270,
70270, 100270 and 150270. Two new batches start at 260270 and 270270.
These are random partitions of the same observations. The original papers'
permutations are unavailable.

| Method | Train / validation / test | Final training | Steps |
|---|---|---|---|
| MTPL | 60 / 20 / 20 | Rebuild after selection on the first 80% | One warm step at 10% penalties, up to two target steps |
| MMTPL | 70 / 20 / 10 | Original 70%, no validation rows | Up to three target steps at p = 1 |

Counts are rounded per task. Initial feature standardization uses the first
training fold. MTPL recomputes its subsequent preprocessing and starts on
refit. Each step uses two inner updates per block. These short fits can be
sensitive to initialization. Accepted target objectives must be nonincreasing.
This does not establish convergence.

## Matched validation

The first minimum validation RMSE determines each winner independently.
All candidates for all arms are evaluated before held-out scoring. The
fourteen start profiles have identical order across arms. Factor penalties
and step sizes are fixed for each profile in the main search.

| Output label | Predictor | How the index is chosen |
|---|---|---|
| full | Fitted model | Own validation scores |
| start | Untrained task slopes plus local offsets | Own validation scores |
| linear | Untrained task slopes without offsets | Own validation scores |
| local | MMTPL with zero task coefficients | Own validation scores |
| global | MMTPL with zero local coefficients | Own validation scores |
| start_at_full | Starting predictor before fitting | Index selected by full |
| full_at_start | Fitted predictor | Index selected by start |

The last two rows isolate updating at two fixed choices. They never enter
selection. The linear control has repeated candidates when the only
difference is the residual fraction. Computer has four distinct raw linear
fits. Its start control has fourteen distinct profiles.

MTPL represents each starting slope with three basis columns. They contain
the mean slope, the deviation from that mean and the intercept direction.
Task loadings start at (1, 1, 0) and sample loadings at (0, 0, offset).
MMTPL instead uses a feature-wise product. The local-only restriction
absorbs task coefficients into local coefficients at entry. It has the
same initial sample predictions as full at that index. The global-only
restriction drops local offsets. Both use [factor balancing](PAIRED.md)
after imposing the restriction.

### Computer

[Rating initialization](rating_prior.py) pools student rating spreads,
shrinks the slope covariance towards its diagonal and adjusts Student t
weights using squared residuals and posterior uncertainty per student and
per repeated design. The prior uses 20 iterations and calibrates slope
variation and the intercept before adding local offsets. All ratings used
for this step come from training rows. The default representation retains
the standardized 13 attributes and an intercept.

### Parkinsons

[Voice initialization](voice_prior.py) replaces five of the 16 log inputs by
invertible log contrasts. A within-subject Gaussian midrank transform uses
training values, with interpolation for queries. The pooled second moment
plus 0.01 I is raised to power −1/8. Double the scale of the transformed
jitter contrast column and normalize the pooled scale. This changes graph
geometry and feature interpretation. No subject ID or timestamp enters
as a predictor.

Seven ridge strengths from 32 to 256 cross two fractions of partially
pooled slopes. The training residual is smoothed by the same Gaussian
kernel as in [the previous study](ROBUST.md). The kernel only initializes
sample offsets. Prediction uses the Weber rule for both datasets. All
profile definitions are in the two initialization modules. Development
used separate validation partitions in the 410010, 420010 and 430010
series. Test errors from this study are never arguments to the searches.

## Optional search and previous implementations

To reproduce the extra search on the two new batches and all previous
controls, keep the main logs in place.

~~~sh
out=results/controlled
for method in MTPL MMTPL
do
  for data in Computer Parkinsons
  do
    python bench/controlled.py "$method" "$data" --out "$out" --adaptive --seeds 260270 270270
  done
done
for seed in 60270 70270 100270 150270 260270 270270
do
  python bench/computer5.py --seed "$seed" --out "$out/baseline/Computer"
  python bench/voice.py --seed "$seed" --out "$out/baseline/Parkinsons"
  python bench/paired_levels.py Parkinsons --ratios --seed "$seed" --out "$out/baseline/ratios"
done
for prefix in mt_baseline mt_baseline/extra
do
  if [ "$prefix" = mt_baseline ]
  then
    set -- 60270 70270 100270
  else
    set -- 150270 260270 270270
  fi
  python bench/mt_search.py Computer --seeds "$@" --out "$out/$prefix"
  python bench/mt_search.py Parkinsons --seeds "$@" --out "$out/$prefix"
  python bench/mt_search.py Parkinsons --ratios --seeds "$@" --out "$out/$prefix"
done
python bench/audit_controlled.py "$out"
~~~

Optuna TPE gets the same 14 profiles per fitted arm. The first eight
use unit penalty multipliers. The last six use independent log ranges
from 1/4 to 4 for each of the three multipliers. The underlying starts
still change from trial to trial. This is a sensitivity check with a
fixed total budget. Version changes can affect TPE proposals. The older
[MTPL](MT_SEARCH.md) and [MMTPL](ROBUST.md) workflows have their own
eight fixed and six adaptive candidates. The additional `ratios` baseline
replaces two Parkinsons features. Comparisons to older versions measure
the combined changes to preparation, initialization and search.

## Optional supervised Computer extension

Repeated designs allow an additional feature map. Fit a rating prior with
spread pooling 0.5 and noise count 2. Average its training residuals for
each distinct design. Remove their least-squares projection onto the
linear attributes and intercept. Move each design along the mean slope
to account for half of the remaining residual. Column scales are
proportional to (0.005 + mean squared slope) to the power 1/8 with unit
root mean square. An unseen design gets only the column rescaling.

This supervised map changes the graph and uses training responses of
other students rating the same configuration. It measures interpolation
among recurring designs. Report it separately from the standard input
study. Map development used validation seeds 441010–441025 and
441030–441049. The first 60 splits revisit the main study. Two more
batches check the frozen procedure on new permutations.

~~~sh
out=results/controlled
for method in MTPL MMTPL
do
  python bench/controlled.py "$method" Computer --out "$out" --seeds 320270 330270
  python bench/controlled.py "$method" Computer --out "$out" --rating-map \
    --seeds 60270 70270 100270 150270 260270 270270 320270 330270
done
python bench/audit_controlled.py "$out" --rating-map
~~~

## Reading the results

`matched_only.csv`, `comparison.csv` and `design.csv` summarize the three
audits. A negative delta favors the arm over its control. Wins are strict,
ties exact, and standard deviations are sample statistics. The main
reference and fresh groups contain 40 and 20 splits. The design study's
corresponding groups contain 60 and 20. Batch and aggregate rows overlap.

RMSE is the mean task RMSE weighted by task size. MAE averages absolute
errors over observations. NMSE weights task MSE divided by sample variance
over tasks with nonzero variance. Computer has very few test ratings per
student. Its `excluded` counts task and split combinations with undefined
NMSE. These partial means are diagnostic only. Do not count them towards
paper coverage. The offline audits check the logs, including reversal of
the two conditional controls, without refitting models. Repeated holdouts
reuse observations and cannot establish independent statistical significance.
