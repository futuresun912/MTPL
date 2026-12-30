# Continuation to the half-power graph penalty

[half18.py](half18.py) compares three ways to fit MMTPL on small
SARCOS and RF1 training sets. They share a warm initialization, two
fusion strengths, three alternating steps per candidate and the
[geometric median predictor](fast_models.py). The third method starts
with the linear graph penalty and ends at exponent 1/2.

## Use the continuation directly

With the [data cache](DATASETS.md) ready, run from the repository root.
This example uses Python 3.11 or later for the -P flag.

~~~sh
PYTHONPATH=bench python -P - <<'PY'
from half18 import data, split, train, queries, evaluate
for name in ("SARCOS", "RF1"):
    x, y = data(name, ".cache")
    g, v, truth, test, targets, means = split(x, y, name, 1830270, 100)
    log, models, _ = train(g, v, truth, means, name, controls=False)
    trial, theta = models["path"]
    print(name, trial, evaluate(theta, queries(g, test), means, targets))
PY
~~~

For a custom warm pair on an MMTPL training graph with p = 1, use
`schedule(g, base, pair, strength, 'path', rate)`. It returns the
personalized coefficients and diagnostic traces. The call takes no
validation or test data. The strength is a fraction of centered training
response energy. The graph and response energy must both be positive.

## Matched schedules

| Arm | Exponents | Fixed endpoint |
|---|---|---:|
| one | 1, 1, 1 | 1 |
| half | 1/2, 1/2, 1/2 | 1/2 |
| path | 1, 3/4, 1/2 | 1/2 |

For each undirected edge with combined weight w and loading difference
of length d, each direction has weight w/2. For exponent p the fusion
cost is F(p) = [sum 2 (w d / 2)^p]^(1/p) over all task and sample edges.
The numerical multiplier at each stage is the chosen strength times
training energy divided by F(p) at the **initial** pair. This keeps
the initial fusion contribution fixed across exponents. The two
strengths are 1/64 and 1/4. All other penalties stay fixed.

Each step uses two inner iterations per block. The step fractions are
1/8 on SARCOS and 1/16 on RF1. The three smoothing parameters are
0.05 divided by 1, 2 and 3. For p = 3/4 the smoothed Laplacian uses
edge coefficients proportional to

    m = 2 (w / 2)^p
    D = sqrt(d² + smoothing²)
    u = (sum m D^p)^(1/p - 1) m D^(p - 2).

The solver checks descent on the current **unsmoothed** stage loss.
For the path we also rescore every candidate under the fixed 1/2
endpoint, using the same response, penalties and graph at every check.
Reject any increase and continue from the old pair. A rejected proposal
still consumes its step. The path therefore has nonincreasing endpoint
loss. It incurs two additional objective checks per strength, using
the already computed edge lengths. The matched budget refers to numbers
of updates and validation scores, not identical wall times.

Select the first minimum validation RMSE separately for each arm.
Only compare training losses at the same endpoint and same strength.
An improvement over the direct half fit can occur without beating the
linear fit. Likewise, monotonic loss within a path does not guarantee
that the path reaches a lower endpoint than direct optimization.

## Common warm pair and controls

All three schedules use the [v14 priors](power14.md) and one extra
candidate per dataset. For RF1 the extra candidate uses the normalized
local secants from [v15](river15.md). The SARCOS candidate uses a
kernel fit to the residuals of the shared-design ridge solve. Write
q, v and a for the three standardized blocks of seven positions,
velocities and accelerations. With d = 7 the kernel is

    exp(-||q - q'||² / (12 d)) × [(1 + 0.05 v·v' / d)² + 0.25 a·a' / d].

Add 0.025 to the diagonal and solve jointly for all seven response
columns. Evaluate the residual function and its derivative at each
training center to initialize local slopes with a compensating
intercept. Apply the [secant correction](power8.md) without changing
the training-center predictions.

For each task compute the four validation RMSEs. Apply a softmax to
−8 times these values divided by their mean, floored at 1e−12. Use
the resulting weights to average task and local coefficient rows
separately in prediction units, before factorization. For the new
task factor take the elementwise square root of the absolute averaged
task coefficient plus 0.1. Divide both its task coefficient and its
local coefficients by that factor. Each model has one set of fitted
MMTPL coefficients at inference. The warm row measures the refactored
start before any optimization.

The two v15 rows repeat the [scaled controls](half15.md), using the
independently chosen strength for each power. The v15 fits differ in
initialization, graph proposals and scaling. Use the three matched rows
to assess the exponent and continuation. The validation block serves
both initialization and strength selection. No test targets enter
either decision. Validation development used seeds 1800100–1800105
to compare kernel constants and local slope proposals.

## Reproduce

Use the [numerical environment](SLOPES.md) and optional
[native libraries](speed17.md) consistently for fitting and replay.
The offline audit requires no data files. Use a fresh output directory.

~~~sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
out=results/half18
python bench/half18.py --check
python bench/half18.py --run SARCOS --out "$out"
python bench/half18.py --run RF1 --out "$out"
python bench/half18.py --summarize --out "$out"
python bench/half18.py --audit --out "$out"
python bench/half18.py --replay --out "$out"
~~~

Each dataset has a reference table for the v15 controls, trials for
all new schedules and a test table with one validation-selected fit
per arm plus the warm row. The trials store the four warm scores and
weights for each task in prior-major order. Stage losses are consecutive
before/after pairs. Proposed losses and the accepted trajectory are
measured under the fixed endpoint. The audit checks these transitions,
coverage, validation choices and the summaries. Replay additionally
refits the first seed per dataset and size. The data-free checks include
a finite-difference derivative check at a fused edge, test response
isolation and rejection of corrupted logs.

In summary.csv, wins counts strict path wins against the named arm.
Negative path_minus_arm favors the path. In objectives.csv each ratio
is the mean path-to-direct final loss ratio at fixed half-power and
strength. The rejected count covers all three steps on every split.

## Paired results

The study uses seeds 1830270 through 1830289 with 200 validation rows,
200 test rows and nested training sets of 100 and 200 rows per task.
The two sizes share validation and test examples. Repeated splits reuse
data. SARCOS pools both GPML files and RF1 samples random rows with
potentially overlapping lag histories. These comparisons concern
interpolation. The published table used different optimization and
initialization procedures.

Each entry is mean test RMSE over the 20 paired splits. Wins refer to
the path against the new direct half-power fit.

| Dataset | Rows | v15 half | Warm | One | Half | Path | Wins |
|---|---:|---:|---:|---:|---:|---:|---:|
| SARCOS | 100 | 2.63080 | 2.60337 | 2.60500 | 2.60524 | 2.60503 | 16/20 |
| SARCOS | 200 | 2.15805 | 2.13746 | 2.13511 | 2.13528 | 2.13521 | 11/20 |
| RF1 | 100 | 7.55348 | 7.59448 | 7.60307 | 7.60303 | 7.60305 | 10/20 |
| RF1 | 200 | 6.06867 | 5.94712 | 5.95199 | 5.95216 | 5.95208 | 15/20 |

Against the v15 half-power fit the path reduced all three mean errors
on both SARCOS sizes and on RF1 at 200 rows. At 100 RF1 rows mean
RMSE and NMSE increased, while MAE decreased. The warm-only predictor
had lower mean RMSE than the path on three of four settings. Most
of the observed gain over v15 appears to come from initialization.

Across the 80 paired comparisons, the direct half fit beat the direct
linear fit on RMSE 29 times. The path beat the direct half fit 52 times
and the linear fit 31 times. All four absolute mean differences between
the path and direct half fit were below 0.00021. The half-power training
loss fell or stayed constant within every path. Yet the final loss was
higher than direct half optimization in all 160 matched fits across
the two strengths. The data give little reason to prefer this
continuation for general use. It remains an optional diagnostic.
