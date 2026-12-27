# Local experiment outputs

Run the [experiment guide](../bench/README.md) to populate this directory. Measurements stay in your working copy. The scripts can summarize new runs independently of any paper reference tables.

| Command or function | Local files produced |
|---|---|
| `mtpl_synthetic()` and `mmtpl_synthetic()` | Per-method synthetic recovery and objective traces |
| `sarcos_demo('results/sarcos_demo.csv')` | Validation candidates and held-out errors, including a duplicate-input diagnostic |
| `benchmark_upstream(...)` | Paired timing and reconstructed training objectives |
| `python bench/run_holdouts.py` | `holdouts.csv`, `table2_comparison.csv`, `ablation.csv` |
| `python bench/mmtpl_half.py` | `mmtpl_half.csv` and `mmtpl_half_summary.csv` |
| `python bench/features.py` | `nonlinear.csv` |
| `python bench/warm_start.py` | `warm_start.csv`, or `early_stop.csv` with `--extended` |

## Optional paper comparisons

To calculate gaps, supply reference values from the [two cited papers](../CITATIONS.bib) in this directory. Use dataset names from the [data guide](../bench/DATASETS.md). Do not use the paper targets for validation, hyperparameter selection or early stopping.

- `ijcai_table2.csv` takes columns `method,dataset,metric,mean` with one row per MTPL metric.
- `pr_table2.csv` takes columns `dataset,method,rmse,nmse,mae` with one row per MMTPL dataset.
- `pr_table4.csv` takes columns `dataset,ntrain,rmse_p1,rmse_p05` with one row per dataset and training size.

Run `python bench/summarize.py` after preparing the two Table 2 inputs. A negative gap indicates lower error than the reference. A missing reference leaves the gap undefined. Keep limited-coverage NMSE and inferred preprocessing separate from comparable results.
