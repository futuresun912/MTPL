# MMTPL with a learned direction for shared regions

[structure18.py](structure18.py) extends the [v17 compact experiment](structure17.md)
to non-axis-aligned group boundaries. It assumes three aligned tasks,
sparse task-wide slopes and piecewise-constant local intercepts. It
keeps the original MMTPL graph, penalties, exact loss checks and
validation rule. Projected neighbor lookup is a separate prediction
option. Neither extension changes the MATLAB defaults.

## Fit and predict

With the bench directory on the Python path, supply the same feature
matrix for all three tasks, one example per row and an intercept column
of ones at the end. Responses have three columns. Features should have
comparable units. The projections use the supplied training scale.

~~~python
from structure18 import fit, predict

model = fit(x_train, y_train, x_validation, y_validation)
ordinary = predict(model, x_test)
along_direction = predict(model, x_test, projected=True)
~~~

The direct fit skips the v17 partition control. Its validation scores
always use the ordinary query geometry, including when the caller
later requests projected lookup. Both predictions use the same fitted
coefficients. The paired experiment below reports both without picking
a winner on test rows.

## Estimation

1. Subtract the task-wide slopes of the training-only [graph warm
   start](structure16.md) from each response. Compute a thin SVD of
   centered training features, excluding the intercept. Consider the
   original feature axes, right singular vectors and directions at
   two-degree intervals from 2 to 178 degrees in the plane of the
   first two right singular vectors.
2. For each direction, sort the training residual vectors by projected
   coordinate, using training order for ties. Sum the mean squared
   residual differences between ranks separated by 1, 2 and 3 places.
   Average over available pairs and tasks separately at each separation.
   Pick the direction with lowest total, breaking ties by candidate
   order. Ignore nearly constant projections with span at most 1e-10.
   If all are constant use the first axis.
3. Fit one-dimensional regression trees to the multivariate training
   residuals. Use the same leaf budgets, minimum leaf size, sparse
   refits and BIC-style training score as v17. Only the tree input
   changes. Refit slopes in the original coordinates. The partition
   determines candidate local intercepts on the original graph.
4. For each power and penalty, retain the polished v16 fit. Try a
   column-balanced regional proposal and one with shrunken local
   offsets. Each must independently improve the unsmoothed objective
   over its matched v16 fit before entering validation. Compare the
   same eight configurations and up to 24 checkpoints per arm. Apply
   the v17 compact rule using validation rows only. The extra direction
   search adds computation even with a matched checkpoint budget.
5. Optionally search for neighbors on the learned scalar coordinate.
   Use its distances for weights and keep all ties at the fifth
   neighbor. Apply the geometric median of their coefficients to the
   original query. This affects prediction only.

## Paired comparisons

Seeds 1840270 through 1840289 use the v16 generator. Each seed has
nested training sizes of 100 and 200, noise standard deviations 0.15
and 0.45, and 200 rows each for validation and testing. The development
checks used seeds 1800000, 1800001 and 1800005. The three designs have
identical labels, responses, true coefficients and active slopes within
each split. Only the synthetic generator knows the true support.

- **Axis** uses the original features.
- **Oblique** applies the v17 reflection to the zero-slope coordinates,
  preserving pairwise distances.
- **Nuisance** multiplies one irrelevant Gaussian coordinate by 18,
  raising its standard deviation from 0.15 to 2.7. It then applies
  the orthogonal factor from QR of a Gaussian matrix, seeded by the
  split seed plus 50000, to all zero-slope coordinates. This changes
  both orientation and neighborhood geometry. The principal direction
  of highest variance can now be irrelevant.

The v17 arm uses the original compact solution. The projected arm
replaces the axis-aligned partition proposal. In both arms, rmse uses
ordinary lookup and lookup uses the same learned direction to isolate
the effect of changing query distances. The direct control routes
queries through each fitted tree and applies the corresponding sparse
slopes and leaf intercepts before MMTPL objective screening. This
control also uses the graph warm start. ARI and support F1 evaluate
effective fitted coefficients, independently of the query rule.

The two changes should be evaluated separately. Compare rmse across
arms to isolate the effect of partitioning and compare rmse against
lookup within each arm to isolate query geometry. Direct tree errors
measure how much the unguarded proposal itself can explain. These
nested samples and shared seeds cannot be treated as independent
replicates. This design favors one-dimensional structure and gives
no guarantee for curved boundaries, unmatched training rows across
tasks or unrelated task-specific partitions.

## Results

Means across 20 seeds and four equally weighted sample-size and noise
settings per design. Both fitted models use the same validation rule.
Higher ARI and F1 are better. Lower RMSE is better in all three columns.

| Design | Partition | ARI | F1 | Original RMSE | Projected lookup RMSE | Direct tree RMSE |
|---|---|---:|---:|---:|---:|---:|
| Axis | v17 | 0.99631 | 1.00000 | 0.55924 | 0.45065 | 0.38458 |
| Axis | projected | 0.99493 | 1.00000 | 0.55928 | 0.45066 | 0.41764 |
| Oblique | v17 | 0.88142 | 0.64478 | 0.57271 | 0.47040 | 0.78286 |
| Oblique | projected | 0.99461 | 1.00000 | 0.55939 | 0.44989 | 0.41959 |
| Nuisance | v17 | 0.59998 | 0.59729 | 0.82393 | 0.53420 | 0.88191 |
| Nuisance | projected | 0.98736 | 1.00000 | 0.79169 | 0.45542 | 0.43142 |

Group ARI rose in 79 of 80 oblique cases with one tie and all 80
nuisance cases. Ordinary RMSE fell in 61 and 67 cases respectively.
On the axis design average ARI slipped slightly and ordinary RMSE
was effectively unchanged. Projected lookup improved both fits,
so the full prediction gain cannot be attributed to the partition
or to the MMTPL penalty. The projected fit with projected lookup
beat v17 with ordinary lookup on 72 axis, 76 oblique and 80 nuisance
cases. Its direct tree control had even lower mean RMSE on all
three designs. These synthetic results support directional region
recovery, with no evidence here that graph regularization outperforms
direct regional regression on prediction.

## Reproduce

Use the [Python setup](SLOPES.md), scikit-learn and the optional
[native kernels](speed17.md) for the numerical environment used here.
No dataset files are required. The reference environment used Python
3.12, NumPy 2.3.5, SciPy 1.17.0 and scikit-learn 1.8.0. Keep linear
algebra and tree implementations fixed for exact replay. Use a fresh
output directory. The two training sizes can run in separate processes.

~~~sh
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
out=results/structure18
python bench/structure18.py --check
python bench/structure18.py --run 100 --out "$out"
python bench/structure18.py --run 200 --out "$out"
python bench/structure18.py --summarize --out "$out"
python bench/structure18.py --audit --out "$out"
python bench/structure18.py --replay --out "$out"
~~~

Each training size has a trials file and a tests file. Summarize
writes summary.csv once, grouped by size, noise, shape, fitted arm
and metric. Delta is the paired change from v17 for the same metric.
For prediction errors, vs_plain compares against v17 with ordinary
lookup, and wins_plain counts strictly lower values. The offline audit
checks the grid, matched reference losses, acceptance decisions,
validation choices, metric ranges and summaries. It cannot recover
predictions from aggregate logs. Replay also refits the first seed
under each of the twelve size, noise and orientation conditions.
