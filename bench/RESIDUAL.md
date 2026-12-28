# MMTPL from a task-linear predictor

How much does fitting both levels add after a good starting prediction?
This experiment starts with zero local coefficients, fits a task-only
pilot, then proposes a residual update before refining both levels. It
keeps the p = 1 MMTPL loss, graph rule and Weber predictor. MTPL uses
a different factorization and is outside this experiment.

## Run

Use the dependencies and optional native builds in [SLOPES.md](SLOPES.md).
Use the same Python, NumPy and native library settings for training and
replay. Floating-point changes can affect the exact replay check.
From the repository root, append `--cache PATH` to the data commands to
use an existing [cache](DATASETS.md). Start with a fresh output folder.

~~~sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python bench/voice9.py
python bench/test_residual.py
out=results/residual
for data in Computer Parkinsons
do
  python bench/residual_study.py "$data" v8 --out "$out"
  python bench/residual_study.py "$data" residual --out "$out"
  python bench/residual_replay.py "$data" residual --out "$out"
done
python bench/residual_study.py Parkinsons metric --out "$out"
python bench/residual_replay.py Parkinsons metric --out "$out"
python bench/audit_residual.py "$out"
~~~

For a validation-only pilot, use a separate folder and add
`--validation-only --seeds 915010 --repeats 2` to the study command.
Development used the 900010, 900030, 911010, 912010, 913010, 914010
and 915010 series. Evaluation uses 20 consecutive seeds from each of
940270, 950270, 960270 and 970270. Each task has about 70% training,
20% validation and 10% test rows. Every arm takes the earliest validation
RMSE minimum over 14 positions and is scored without refitting. No
candidate selection uses the test set. Splits share observations. They
measure interpolation within students or subjects, without evaluating
generalization to new students, new subjects or future recordings.

## From the pilot to a residual step

- **v8** replays the fixed [local slope study](SLOPES.md) on these new
  splits, using the 14 distinct Computer global configurations.
- **residual** keeps the same feature representation. Use the existing
  rating or voice prior to initialize task slopes. Zero the local part.
  There are four distinct raw Computer starts among the 14 positions.
  Apply the Computer intercept rescaling, scalar balance and up to three
  task-only pilot steps. Each comparison shares the pilot at a given
  profile. For the local restriction the pilot task rows are folded into
  the individual rows, retaining all starting predictions.
- **metric** repeats the residual experiment on a separate supervised
  Parkinsons representation. After the original log contrasts and rank
  transform, [voice9.py](voice9.py) estimates within-group covariance
  from 2–6 equal training motor scores in the same subject. Tied scores
  need not be from the same session. Solve the generalized eigenproblem
  for total versus within-group covariance, adding 0.012 I to both.
  Scale each direction by the cubed eigenvalue and normalize the overall
  training standard deviation to one. With fewer than 16 within-group
  degrees of freedom use the identity. This changes graph and query
  distances. The held-out labels, time and session IDs do not enter.

For Computer, average training residuals by design and remove the least
squares projection onto the linear design. At each design fit a ridge
slope (0.01) on its neighborhood including itself, the 11 nearest other
designs and ties. Convert the slope to a loading with the regularized
inverse a/(a²+0.001) of the corresponding task factor. The step size
depends on the profile and the objective check.

For Parkinsons, smooth each subject's training residuals with a Gaussian
kernel of squared bandwidth 8 and ridge 0.5. Use its gradient as a local
slope with inverse a/(a²+0.005). Adjust the intercept to preserve the
smoothed prediction at each center when its factor is nonzero. The
amplitude averages the profile value and a gain in [0,1]. The gain
regresses the pilot residuals on the smoother's leave-one-out predictions
with a denominator floor term of 1e-6. Only the smoother leaves a row out.
The pilot and input transform are held fixed. A separate fixed-gain replay
turns off this adaptation at the full model's selected profile.

The second phase divides all three pilot penalties by 256. The weaker
penalty allows departures from exact fusion. The CSV fields factor,
fusion, l1 and rate describe the pilot. The residual field specifies the
nominal gain, slope is one and fraction damps local refinement. Starting
from the pilot, try the proposed step at 1, 1/2, 1/4 and 1/8, accepting
the first strict decrease of the exact target objective or retaining the
original. Run up to two more outer iterations with two inner steps,
local damping 1/4 and rate 1/4 on Computer or 1/16 on Parkinsons.
Finally try to remove each task's mean training residual with an intercept
step using the same backtracking rule. Objective monotonicity is checked
within each penalty regime. Pilot and target losses are on different scales.
This is an early-stopped fit, without a claim of convergence.

## Interpret the controls

| Label | Meaning |
|---|---|
| start | Task-linear initializer before the pilot |
| proposal | Pilot plus accepted residual step, before joint refinement |
| plain | Full fit and final intercept step, skipping the residual proposal |
| uncentered | Full fit before the last intercept step |
| full | Both levels with the final intercept step |
| global | Only task rows, including the final intercept step |
| local | Only individual rows, without the final intercept step |
| local_shift | Only individual rows, including a uniform intercept step per task |

The primary single-level comparisons use **global and local_shift**.
The latter can represent the same task-wide correction through the
local rows. Its L1 cost can differ. Compare full to proposal to assess
the entire post-proposal refinement, and to plain to assess the proposed
residual direction. Lower loss relative to start alone cannot establish
the contribution of joint learning. Local-only and full backtracking may
accept different fractions because their regularizers differ.

The audit verifies the grids, restrictions recorded in the logs, objective
endpoints, test coverage, earliest minima and fixed-profile replays. With
`selection=independent` each arm selects its own validation minimum.
With `selection=at_full` every control uses the full model's chosen index.
The validation field of a replay row is the full model's selection score.
The fixed-index replay is a diagnostic, with no extra model selection.
The summary gives full minus control, paired sample standard deviations,
strict wins and ties. The both column requires the full model to beat both
single-level models on one split. The triple column additionally requires
beating proposal (start for v8). The excluded column counts task/split
pairs with undefined NMSE. Computer NMSE has partial coverage because
two test scores can be equal. Do not count it as a complete reproduction.
