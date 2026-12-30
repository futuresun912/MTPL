# Shared regions with curved or intersecting boundaries

[structure19.py](structure19.py) adds multivariate splits to the
[projected MMTPL study](structure18.md). This Python option assumes
three aligned tasks with sparse task-wide slopes and shared regions
for their local intercepts. The MATLAB defaults stay unchanged.

## Fit and predict

Supply training and validation designs as rows, with a final column
of ones. Each response matrix has three columns. Use the same feature
units across splits. The tree learns directions on the supplied scale,
so dominant nuisance variation can hide a relevant direction. The
training responses must define a nonzero fusion scale.

~~~python
from structure19 import fit, predict

model = fit(x_train, y_train, x_validation, y_validation)
predictions = predict(model, x_test)
~~~

A selected regional fit stores one coefficient vector per task per
leaf, the transformation and its tree. It verifies exact coefficient
equality within each leaf before discarding training rows. With 200
training rows the leaf budget bounds this at 14 coefficient vectors
per task. If a polished v16 fit wins, the model retains its original
graph and uses ordinary nearest-neighbor prediction.

## Training rule

1. Compute the common graph-based warm start and subtract its task
   slopes from the training responses. Retain the best one-dimensional
   tree from v18, including the constant candidate.
2. Center the training features, excluding the intercept. Compute a
   thin singular value decomposition. Give a multivariate regression
   tree the centered features, principal components, cumulative squared
   norms of principal component prefixes, and projections of the first
   two components at four-degree intervals from 0 to 176 degrees.
   Include the same projections of the pair (a² − b², 2ab), with a and
   b the first two components. The squares allow curved splits and the
   product allows interactions. No true direction or group labels enter
   the tree.
3. Fit leaf budgets from two through the integer part of √n. For each
   proposed partition refit sparse slopes in the original coordinates
   and local intercepts with the [v17 training score](structure17.md).
   Keep the one-dimensional proposal unless a multivariate proposal
   strictly lowers this score. The added search costs computation and
   can overfit, especially when the original projection already works.
4. Each arm receives the same eight polished fits, covering both graph
   powers and four strengths. For each fit try the chosen partition
   with balanced factors and with shrunken offsets. Each candidate
   must reduce the unsmoothed MMTPL objective relative to its matched
   polished fit before it can enter validation. There are at most
   24 validation checkpoints per arm. Apply the v17 one-standard-error
   rule using ordinary lookup for all arms. The routing comparisons
   use this frozen choice.

## Paired designs and controls

Seeds 1940270 through 1940289 use nested training sizes of 100 and 200,
with the same 200 validation and 200 test rows. Noise standard
deviation is 0.30. Development used seeds 1900000 through 1900003.
The [v16 generator](structure16.md) supplies three active slopes,
four intercept levels and three aligned responses.

- **Sectors** uses two independent coordinates uniform on [−3, 3].
  Their signs determine four quadrants.
- **Bands** uses the same two coordinates and radii 1.6, 2.3 and 2.9
  to determine four concentric regions.
- **Oblique** retains [v18's one-direction design](structure18.md)
  as a check for regressions on a simpler problem.

Only the synthetic generator knows the active coordinates. In the first
two designs it replaces two inactive coordinates, then rotates all
inactive coordinates together with the orthogonal factor of a Gaussian
matrix seeded by the split seed plus 50000. The two high-variance
coordinates favor a method operating on the leading principal plane.
The bands also favor a feature dictionary containing squared radii.
These experiments test specific geometries. They do not establish
generalization to arbitrary boundaries or task-specific partitions.

The **v17** arm uses a tree on the original axes. **Projected** is the
v18 single-direction tree. **Adaptive** uses the training comparison
above. ARI scores group recovery using equal fitted coefficient vectors
and support F1 scores recovery of nonzero features. Both are higher
when recovery is better. All prediction columns are mean per-task test
RMSE, where smaller is better.

- **Original** uses ordinary nearest-neighbor lookup.
- **Projection** uses the same v18 scalar projection in every arm for
  nearest-neighbor lookup.
- **Leaf** routes the guarded fit through its selected partition. If a
  polished v16 fit wins, this column equals Original.
- **Direct** routes through the arm's unguarded proposal with sparse
  slopes and full offsets. It retains the training graph warm start
  and skips objective screening and validation. This measures how much
  the proposed tree already explains.
- **Regional** counts selections of either guarded regional checkpoint.

## Paired results

Means across both training sizes, each with 20 seeds. Repeated designs
and training sizes share rows and seeds. Counts describe the observed
cases without assuming independent replicates.

| Design | Fit | ARI | Support F1 | Original | Projection | Leaf | Direct | Regional |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| sectors | v17 | 0.81382 | 0.65447 | 0.61216 | 0.97297 | 0.68430 | 0.78270 | 15 / 40 |
| sectors | projected | 0.88387 | 0.44337 | 0.62129 | 0.99386 | 0.62129 | 0.89028 | 0 / 40 |
| sectors | adaptive | 0.90616 | 0.96786 | 0.59480 | 0.96328 | 0.50728 | 0.50397 | 38 / 40 |
| bands | v17 | 0.40411 | 0.52348 | 1.06721 | 1.19560 | 1.07919 | 1.16540 | 8 / 40 |
| bands | projected | 0.41169 | 0.42973 | 1.07613 | 1.20570 | 1.07613 | 1.10587 | 0 / 40 |
| bands | adaptive | 0.73095 | 0.95476 | 1.03418 | 1.17266 | 0.74927 | 0.76224 | 39 / 40 |
| oblique | v17 | 0.92164 | 0.57034 | 0.52287 | 0.43715 | 0.57456 | 0.77291 | 9 / 40 |
| oblique | projected | 0.99808 | 1.00000 | 0.51038 | 0.41692 | 0.39244 | 0.39233 | 40 / 40 |
| oblique | adaptive | 0.88996 | 0.94375 | 0.51061 | 0.41808 | 0.40184 | 0.40205 | 40 / 40 |

Relative to Projected, Adaptive reduced Leaf RMSE in 34 of 40 sector
cases and 38 of 40 band cases. The respective drops in mean RMSE were
18.35% and 30.37%. Keeping ordinary lookup reduced mean RMSE by only
4.26% and 3.90%. The direct tree had slightly lower mean error on
sectors and slightly higher error on bands than guarded leaf routing.
Most of the gains can be obtained with the tree itself.

The enlarged feature set won the training comparison on all sector
and band cases and on 19 of 40 oblique cases. On oblique data the
adaptive fit recovered 3.65 groups on average. Mean ARI dropped
from 0.9981 to 0.8900 and mean Leaf RMSE rose by 2.39%. Keep the
one-direction method available when a single projection is plausible.

## Reproduce

Use the [Python dependencies](SLOPES.md), scikit-learn and the
[native kernels](speed17.md) for the reference numerical environment.
No external datasets are required. Use a fresh output folder from the
repository root. The two training sizes can run in parallel.

~~~sh
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
out=results/structure19
python bench/structure19.py --check
python bench/structure19.py --run 100 --out "$out"
python bench/structure19.py --run 200 --out "$out"
python bench/structure19.py --summarize --out "$out"
python bench/structure19.py --audit --out "$out"
python bench/structure19.py --replay --out "$out"
~~~

Each run writes trials and tests for one training size. The tests
field `source` records the winning proposal family before the
objective guard. The value `quadratic` denotes the enlarged feature
set, even when the tree uses only linear cuts. The field `stage`
records the final validation choice. The summary reports changes
against Projected at the same metric. For Leaf, `vs_lookup` compares
against the v18 fit with projected lookup and `vs_direct` compares
against the same arm's direct tree. Both differences favor Leaf when
negative. Win counts use strict inequalities.

The offline audit checks coverage, matched references, guards, model
choices, routing consistency and summaries. Replay additionally refits
all six size and design combinations for the first seed and requires
the same CSV rows. Exact replay depends on the numerical environment,
including singular vector conventions and tree implementation.
