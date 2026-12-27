# Regression data and conventions

The Python loader uses the cache directory passed to `load(name, root)`.
It checks SHA-256 on both downloaded and existing files. Use a separate
cache for these public source files. To prepare the data in advance, run
the following from the repository root.

```sh
PYTHONPATH=bench python - <<'PY'
from datasets import load
for name in ("SARCOS", "School", "Computer", "Parkinsons", "Sales", "Isolet",
             "Housing", "WQ", "RF1", "SARCOS_full"):
    X, y = load(name, ".cache")
    print(name, len(X), X[0].shape[1], sum(map(len, y)))
PY
```

Python needs NumPy and SciPy. Isolet also uses the system GNU `gzip`
utility or the optional `unlzw3` package. Each call returns one list of
sample-by-feature matrices and one list of response vectors. The loader
omits intercept columns. The benchmark adds an intercept and estimates
feature scales on each training partition.

| Key | Tasks | Input columns | Rows | Source and interpretation |
|---|---:|---:|---:|---|
| School | 139 | 27 | 15,362 total | [MALSAR](https://github.com/jiayuzhou/MALSAR/tree/master/data). One school per task. Drop the constant last column. |
| SARCOS | 7 | 21 | 1,000 per task | [IJCAI release](https://github.com/JiankunWang912/MTPL/tree/main/data/SARCOS). The supplement specifies a 1,000-record subset. Tasks have different inputs. The loader concatenates 600 training, 200 validation and 200 test rows in that order. |
| SARCOS_full | 7 | 21 | 48,933 shared | [GPML](https://gaussianprocess.org/gpml/data/). Concatenate both files for the PR random holdouts. A joint torque defines one task. |
| Sales | 811 | 5 | 38,117 total | [UCI Weekly Sales](https://archive.ics.uci.edu/dataset/396/sales+transactions+dataset+weekly). Use the supplied normalized weekly series. Five weeks predict the sixth, giving 47 windows per product. |
| Isolet | 5 | 617 | 7,797 total | [UCI Isolet](https://archive.ics.uci.edu/dataset/54/isolet). Ordered groups of 30 speakers have sizes 1,560, 1,560, 1,560, 1,558 and 1,559. Use the numeric letter code. Fit 100-dimensional PCA in the benchmark after splitting. |
| Parkinsons | 42 | 16 | 5,875 total | [UCI Telemonitoring](https://archive.ics.uci.edu/dataset/189/parkinsons+telemonitoring). Group by subject. Use only the 16 voice measures. The default response is motor UPDRS. The separate key `Parkinsons_total` loads total UPDRS. The papers leave the response choice unspecified. |
| Computer | 190 | 13 | 20 per student | [PMTK](https://github.com/probml/pmtk3/tree/master/data/conjointAnalysisComputerBuyers). Use purchase ratings and the design matrix without its leading constant. |
| Housing | 5 | 6 | 985 total | [Sacramento CSV mirror](https://github.com/drabastomek/practicalDataAnalysisCookbook/blob/master/Data/Chapter01/realEstate_trans.csv). Infer one task per sale date. Use numeric ZIP, beds, baths, square footage, latitude and longitude. The loader returns USD. The benchmark applies per-task training min-max scaling to prices. The paper omits the exact grouping and price transformation, so comparisons are approximate. |
| WQ | 16 | 14 | 1,060 shared | [OpenML 41491](https://www.openml.org/d/41491). The numeric matrix matches [MULAN](https://github.com/tsoumakas/mulan/blob/master/data/multi-target/wq.arff). PR Table 1 and the chemical-prediction description specify the direction. Use the last 14 bioindicator columns to predict each of the first 16 water properties. |
| RF1 | 8 | 64 | 9,125 shared | [MULAN](https://github.com/tsoumakas/mulan/blob/master/data/multi-target/rf1.arff). The last eight columns are 48-hour targets. Fill each missing lag from the closest available more recent reading of the same gauge in the same input row. This affects 3,264 entries in the first 120 records. |

## Limits on interpretation

- Random holdouts follow the papers' general design. Sales windows overlap
  and UCI precomputes normalization across 52 weeks. RF1 also contains
  overlapping lag histories. Use chronological holdouts and training-only
  preprocessing on raw series for claims about future forecasting.
- The fixed SARCOS example contains 31 distinct exact (input, response)
  overlaps across the pooled train/validation and test sets, summed over
  seven tasks. These duplicates are present in the release. The full GPML
  files and repeated random holdouts define different experiments.
- A task with constant test responses has undefined variance-normalized
  squared error. This occurs especially on Computer with two test ratings
  per student and on Sales. Check the coverage alongside NMSE. RMSE and
  MAE remain defined for these tasks.
- Dataset citations, terms and attribution obligations remain with the
  original providers. The download cache is separate from the source tree.
