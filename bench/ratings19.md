# Computer ratings with task edges controlled from the first fit

[ratings19.py](ratings19.py) separates three comparisons for MMTPL.
A student can learn alone, students can share a factor penalty and
initialization, and the model can explicitly fuse task loadings.
The [v18 study](centering18.md) switched off edges only in its final
two iterations. Here the edge choice covers every fitting stage.

## Predict on new queries

This calibrated estimator is specific to the Computer design. Students
rate distinct products from a common catalogue. Each student needs the
same number of training rows and at least one unseen design. The pooled
training data and each masked training fold must cover the catalogue.
The final column is a unit intercept. Training rows determine all scales.

~~~sh
PYTHONPATH=bench python -P - <<'PY'
from ratings19 import load, partition, train, predict
raw = load('Computer', '.cache')
x, y = partition(*raw, 'Computer', 'MMTPL', 1910270)
fold, theta, trace = train(x[0], y[0], x[1], y[1], refit=True)
predictions = predict(fold, theta, x[2])
print(trace['trial'], len(predictions), predictions[0].shape)
PY
~~~

Use `refit=False` for the original 14-row training protocol. With
`refit=True`, choose the profile on the same validation split, then
rebuild the model and its masked calibration on 18 rows. Only the
original two test ratings per student remain unseen. This changes the
effective training size. Both endpoints are reported below.

## Controls

Each of 20 seeds from 1910270 through 1910289 independently permutes
the 20 ratings of each of 190 students. The first 14 rows train the
candidate models, the next four select the profile and the last two
score the frozen choices. No control chooses between the endpoints.
The two families below have different initializers and search spaces.

**Original binary inputs with an intercept**

- Ridge fits each student separately, tuning the penalty on that
  student's four validation ratings. The three penalties are 4, 16
  and 64. The intercept penalty is 1% of the slope penalty.
- Independent uses the same student-only data from start through
  selection, refit and prediction. Each student solves the single-task
  local problem with the global loading held at zero. The row norm
  reduces to an absolute value. All six profiles cross the three ridge
  penalties with local residual fractions 0 and 1/2. The task-specific
  center, graph, gradients, step bounds, retries and stopping decisions
  are independent. [isolated.batch](isolated.py) vectorizes those solves
  for equal lengths up to 30. [The parity test](test_isolated.py)
  compares each profile against separate single-task solver calls.
- Local, No edges and Joint use the same six profiles and unpooled
  ridge starts. Each selects one profile by mean validation RMSE over
  all students. Local folds the ridge term into the sample loadings and
  holds task loadings at zero throughout optimization. The factor norm
  still couples students. No edges retains the task loadings and removes
  all task edge weights. Joint uses the full graph. All three use
  exponent 1, factor and fusion penalties 1/4, L1 penalty 1/64,
  step fraction 1/2, three outer iterations and two inner steps.

**Calibrated inputs**

- Calibrated follows [v18](centering18.md) with pooled training scales,
  empirical Bayes initialization, four masked training folds, 14
  validation profiles, conditional centering and two final updates.
- Disconnected keeps the same search and sets every task edge weight
  to zero before the pilot, including in each masked fold. This also
  applies during refitting. The study uses unit power. Sample edges,
  the row norm, rating prior and cross-fitted calibration stay active.
  Each arm selects its own profile. Set `task_edges=False` in `train`
  to request this control.

## Results

Mean test errors across the 20 splits. Both RMSE and NMSE first score
each student. NMSE excludes students with test variance at or below
1e-15. Pooled divides summed per-student MSE by summed sample variance
and includes all students. Test sets overlap across seeds.

| Fit size | Arm | RMSE | NMSE | MAE | Pooled |
|---:|---|---:|---:|---:|---:|
| 14 | ridge | 1.915226 | 2.649954 | 1.744003 | 0.843707 |
| 14 | independent | 1.878326 | 2.627402 | 1.699722 | 0.829784 |
| 14 | local | 1.899405 | 2.605489 | 1.725724 | 0.828796 |
| 14 | no_edges | 1.871992 | 2.516921 | 1.700714 | 0.803484 |
| 14 | joint | 1.888232 | 2.570018 | 1.714548 | 0.818043 |
| 14 | disconnected | 1.460761 | 1.803593 | 1.302383 | 0.522317 |
| 14 | calibrated | 1.454855 | 1.754823 | 1.295432 | 0.519355 |
| 18 | ridge | 1.831769 | 2.425049 | 1.668292 | 0.768738 |
| 18 | independent | 1.773072 | 2.323948 | 1.604928 | 0.736802 |
| 18 | local | 1.803820 | 2.366518 | 1.640788 | 0.744507 |
| 18 | no_edges | 1.770515 | 2.254702 | 1.609052 | 0.716971 |
| 18 | joint | 1.795899 | 2.359160 | 1.631648 | 0.737154 |
| 18 | disconnected | 1.425692 | 1.693019 | 1.272793 | 0.494898 |
| 18 | calibrated | 1.409322 | 1.628294 | 1.255885 | 0.484271 |

Calibrated beat Independent in 20/20 splits at each training size.
This comparison includes differences in preprocessing, calibration
and budget. Isolating the task-edge option within the calibrated
family gives 14/20 wins before refitting and 17/20 after it. The
mean RMSE improvements were 0.00591 and 0.01637. Omitting one split
at a time gave mean improvements from 0.01380 to 0.01754 after refit.
Refitting itself lowered calibrated RMSE in 19/20 splits.

With the simpler ridge starts, Joint beat No edges in just 2/20 and
1/20 splits. Joint beat Local in 17/20 and 18/20 splits but lost to
Independent on average. These contrasts distinguish a benefit of
task loadings from a benefit of task edges. The evidence for task
edges depends on initialization and calibration.

A timing check on the first seed compared all six profiles for 190
students with 14 training rows. The two run orders were reversed.
Median process CPU time for constructing graphs and fitting models
fell from 2.79 s to 0.26 s. The largest absolute coefficient difference
was 1.34e-15 or less. This measures one split on a shared CPU and
excludes validation, file access and the calibrated estimator.

## Reproduce

Use the [reference environment](requirements.txt), [data cache](DATASETS.md)
and the optional native libraries described in [the v18 guide](centering18.md).
Run the two blocks in a fresh folder. They can run concurrently.

~~~sh
out=results/ratings19
python bench/ratings19.py --check
python bench/ratings19.py --run plain --out "$out"
python bench/ratings19.py --run calibrated --out "$out"
python bench/ratings19.py --summarize --out "$out"
python bench/ratings19.py --audit --out "$out"
python bench/ratings19.py --replay --out "$out"
~~~

Trials record validation RMSE in student-major order for the two
independent controls and one value per candidate for shared searches.
The loss column tracks the selected shared fit, restricted to the
last continuation for the calibrated family. The tests file records
all frozen test scores. Summary differences are reference minus arm
within each family. Negative values favor the reference. The audit
checks coverage, selections, descent and score consistency. Replay
also computes both blocks again for the first seed.
