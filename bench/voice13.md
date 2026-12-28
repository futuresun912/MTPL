# Comparing MMTPL levels under a loading budget

Can a shared task row improve prediction when the number of stored
coefficients is limited? This optional experiment adds a sparse proposal
to the [v12 fit](voice12.md). It keeps the graph, original objective,
two acoustic pipelines and within-subject split. The sparsification
rule was developed after publication. The MATLAB solvers are unchanged.

## Run

Use the [data cache](DATASETS.md) and [Python environment](SLOPES.md).
Use a fresh output directory, and pass `--cache PATH` to data commands
for a nondefault cache. Training and replay should use matching backends.

~~~sh
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
out=results/voice13
python bench/test_voice13.py
python bench/packed13.py --check
for version in metric residual
do
    python bench/voice13.py "$version" --out "$out"
    python bench/voice13.py "$version" --out "$out" --stress
done
python bench/audit_voice13.py "$out" --replay
python bench/packed13.py --measure "$out"
python bench/audit_voice13.py "$out"
python bench/packed13.py --audit "$out"
~~~

Three batches of 20 start at 1360270, 1370270 and 1380270. To run them
separately use `--bases SEED` for training and `--base SEED` for replay.
Run the historical split 1200283 separately for each feature pipeline.
The last two commands verify existing logs offline. Development used
the training and validation portions of the 13500xx seeds. Different
partitions of the same subjects can share records.

## Proposal and objective check

1. Compute the original `v12` joint and `v12_local` fits from the same
   task pilot. The local control folds task loadings into individual
   rows and keeps task rows fixed at zero. Both fits retain the task
   factors. Keep the older task-only model as `global`.
2. For both fits, rank the 16 acoustic loadings in all local rows by
   `abs(b) * abs(a)**0.25`, interpolating between loading size and the
   magnitude of the corresponding effective slope. Break exact ties
   by row-major index. Let N be the number of training rows. Keep N
   intercept slots and up to 8N other slots. Charge the joint fit all
   42 × 17 task slots against this limit, including the task intercepts.
   Both methods also use 42 × 17 factor entries.
3. For training row i, let r be the contribution of the removed terms
   at that row, and h its task's intercept factor. Add
   `r*h/(h*h+0.0001)` to that row's intercept loading. This can reduce
   the change at its center. It does not guarantee identical predictions.
4. Minimize the penalty along the positive scalar rescaling that
   leaves predictions invariant. Accept the trial only if the exact
   original objective is at most the corresponding final v12 value.
   If rejected, repeat with 12N other slots, then fall back to the
   dense v12 fit. Check `limit` to distinguish these outcomes. An
   objective decrease includes the effect of rebalancing. It cannot
   be attributed exclusively to sparsity.

`total` counts 16N local slope slots. `limit` counts the positions
masked, `pruned` counts previously nonzero entries set to zero, and
`kept` counts surviving nonzeros. `effective_zeros` counts exact zero
slopes *after* combining task and local rows and multiplying by factors.
A zero local loading can still yield a nonzero slope. The reported
sparsity is a storage property, not an instance-wise feature selection
claim. Scalar rescaling changes L1 norms. Compare `sparse_l1` with
`folded_l1` for two representations with the same factors and predictions.

## Interpreting a comparison

The primary `independent` policy selects each arm's earliest minimum
validation RMSE over 14 profiles. `at_full` uses the sparse joint winner's
index for all arms. The replay refits the five arms at this index and
checks subject-level metrics for four of them. The offline audit checks
trial coverage, objectives, decisions and summaries. The optional
`adaptive.csv` compares two 28-candidate policies choosing dense or
sparse by validation RMSE within each level. Ties retain the dense fit.
`choices.csv` records the decisions. Historical stress rows never enter
the main averages. Scores measure interpolation within 42 subjects.
A lower average does not imply uniform superiority across subjects.

## Store the parameter pair

The [joint-only runner](tune12.md) accepts `--sparse`. For a selected
profile `p` and a training `study` from the corresponding voice pipeline,
use this example with the bench directory on the Python path.

~~~python
import numpy as np
import voice13
from packed13 import pack, unpack
from fast_models import parameters

capture = {}
theta, info = voice13.models(study, p, {}, version,
                             full_only=True, capture=capture)['full']
np.savez('pair.npz', **pack(*capture['full']))
with np.load('pair.npz', allow_pickle=False) as data:
    restored = parameters(study.g, *unpack(data))
np.testing.assert_array_equal(theta, restored)
~~~

Packing uses one bit per local slot plus the stored doubles, padding
each row to a whole byte. Both the factors and task loadings remain
dense. Negative zeros are stored explicitly. The benchmark compares
uncompressed NPZ buffers for the same sparse pair in two encodings,
checks every parameter and prediction byte and records the first
selected split in each batch. It covers parameter storage only.
Retain the training graph, preprocessing and task means separately.
Prediction still materializes dense effective coefficients.
