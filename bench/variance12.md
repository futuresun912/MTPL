# How often does a random voice holdout have a tiny NMSE denominator?

This diagnostic counts possible row subsets of each Parkinsons task.
It uses **all observed responses**, including held-out rows. Run it
separately after the predictive experiments. Do not use it to fit a
model, tune a hyperparameter, choose a seed, remove a subject or change
the error metric. The calculation uses no feature values or predictions.

## What the numbers mean

Let V be a task's sample variance over all its observations. Let S be
the sample variance of its test responses. Both divide the centered sum of squares by the
corresponding sample size minus one. The script examines S = 0 separately from
0 < S ≤ V / d for d in {1000, 10000, 100000}. These thresholds describe
the size of the denominator. They do not determine a prediction error.
An accurate fit can still have a small normalized error when S is tiny.

The two rows of the following comparison refer to the test sample sizes
used by the two protocols in [repeated.py](repeated.py). The comparison
concerns the sampling designs alone. Both use the same 42 tasks and 5,875
motor scores. Rounding occurs within each task.

| Test design | Event in at least one task | One split | At least once in 60 splits |
|---|---|---:|---:|
| MMTPL, 590 test rows | S = 0 | 0.36859% | 19.87322% |
| MMTPL, 590 test rows | 0 < S ≤ V / 1000 | 0.25259% | 14.07936% |
| MTPL, 1,176 test rows | S = 0 | 0.000165% | 0.009918% |
| MTPL, 1,176 test rows | 0 < S ≤ V / 1000 | 0.000620% | 0.037214% |

These are conditional probabilities for uniform sampling without
replacement **within** each task, independent across tasks and repeats,
given the fixed observed response table. Repeats may share observations.
No claim is made about a new population or a chronological split. The
events in distinct rows can occur in different tasks of the same split.

The 60 fixed [v11 MMTPL splits](voice11.md) contained one split with
0 < S ≤ V / 1000 and none with S = 0. Each pair of acoustic pipelines
shares the same responses and counts only once. The primary evaluation
still divides task MSE by S whenever S > 1e-15. The response resolution
here makes the smallest possible positive variance at least
10⁻⁸ / k for k test rows, well above this tolerance.

## Count all small-variance subsets

The recorded responses have at most four decimal places. Multiply by
10,000 and check the conversion before working with integers. For a
multiset of m scaled values z define

~~~text
D(z) = m sum_i z_i² − (sum_i z_i)² = sum_{i<j} (z_i − z_j)².
~~~

The unscaled sample variance is D(z) / (10⁸ m (m − 1)). A test subset of
size k from n rows qualifies for a positive tail count exactly when

~~~text
0 < D(test) d n (n − 1) ≤ D(all) k (k − 1).
~~~

Rows are distinguishable even if responses coincide. For each distinct
value of multiplicity c, taking j rows has weight binomial(c, j). A
depth-first search visits the chosen distinct values in increasing order
and multiplies these weights. An independent check of the zero count sums
binomial(c, k) over all distinct values.

To prune, suppose the chosen prefix has k − r values with sum s and sum
of squares q. Among future eligible rows let a and b be the sum and sum
of squares of the r smallest values. The prefix pair cost plus the minimum
possible cross cost is

~~~text
k q − s² + (k − r) b − 2 s a.
~~~

Every remaining value is at least as large as every chosen prefix value.
The r smallest available rows thus minimize the cross cost. Pairs inside
the new rows add a nonnegative amount. The bound is nondecreasing as the
candidate starting index increases. Once it exceeds the largest tail
threshold, the remaining branches cannot qualify. Runtime depends on the
number of distinct scores and the threshold. The code targets small
tails on this dataset.

The per-task probability is the count divided by binomial(n, k). If these
probabilities are pᵢ, the chance of at least one event in R independent
splits is 1 − [∏ᵢ (1 − pᵢ)]ᴿ. All counts and probability calculations use
integers or exact fractions until the final summary converts to floats.

## Reproduce

Use the [data cache](DATASETS.md) and Python environment described in
[SLOPES.md](SLOPES.md). No compiled extension is needed. Run from the
repository root with a fresh output directory.

~~~sh
out=results/variance
python bench/variance12.py --check
python bench/variance12.py --out "$out" --cache .cache
python bench/variance12.py --audit "$out"
python bench/variance12.py --replay "$out" --cache .cache
~~~

* `counts.csv` has 84 rows, two protocols by 42 tasks. It records integer
  pair sums, subset counts and counts of each event.
* `reference.csv` stores only the denominator data for 2,520 v11
  task/split pairs. The task index is zero-based and follows the loader.
* `summary.csv` gives the number of tasks with positive event probability,
  probabilities for 1, 10 and 60 splits and observed v11 split counts.
  The latter field is empty for the MTPL design.
* `--audit` checks the table structure, fold sizes, consistency of counts
  and historical coverage, and recomputes the entire summary offline.
  `--replay` additionally reconstructs the exact counts and historical
  draws from the dataset. `--check` compares pruning with exhaustive
  subset enumeration on small examples.
* To check the saved v11 denominators against both acoustic pipelines,
  append `--v11-tasks results/voice11/tasks.csv` to the audit or replay.
  Only the version, seed, task index, test size and variance are compared.
