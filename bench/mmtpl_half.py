"""Paired Table 4 sensitivity study. Use the repository root as cwd.

    python bench/mmtpl_half.py --cache .cache --octave octave-cli
    python bench/mmtpl_half.py --sizes 800 1200 1800 --repeats 10 --append

The first command covers 100, 200, 300, and 500 training observations
per task using ten repetitions. The second adds ten paired repetitions
at each larger size. Each permutation reserves 200 validation and 200 test
rows. The exact published permutations are unavailable. Two validation
candidates, a short solver budget, and a graph-size-dependent lambda are
specified in mmtpl_half_run.m. The outputs report the signed difference
between the new and published means. Smaller RMSE is better.

The optional --adaptive protocol calibrates fusion strength at a common
training-only warm start. The validation budget and initialization grid are
the same for both exponents. In the resulting CSV a zero in the ridge
column requests per-task leave-one-out estimates on the training design.
The lambdaGraph column records the actual coefficient of Eq. (12).
Use a separate output file for this protocol.

    python bench/mmtpl_half.py --adaptive --start 51500 --out results/adaptive.csv

Temporary MAT files transfer source arrays to the MATLAB implementation.
Only the train rows determine means, scales, initialization and graph.
"""
import os
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"
import csv
from argparse import ArgumentParser
from collections import defaultdict
from statistics import mean, stdev
from pathlib import Path
from subprocess import run
from tempfile import TemporaryDirectory

import numpy as np
from scipy.io import savemat

from datasets import load


def summarize(results, reference):
    """Aggregate over matched seeds. Gaps are signed (new minus published)."""
    table = {}
    if Path(reference).is_file():
        with Path(reference).open(newline="") as f:
            table = {(r["dataset"], int(r["ntrain"])): r for r in csv.DictReader(f)}
    pairs = defaultdict(lambda: {1.0: {}, .5: {}})
    with Path(results).open(newline="") as f:
        for r in csv.DictReader(f):
            key = r["dataset"], int(r["ntrain"])
            block = pairs[key][float(r["p"])]
            seed = int(r["seed"])
            if seed in block:
                raise ValueError(f"Duplicate observation for {key}, seed {seed}")
            block[seed] = float(r["test_rmse"])
    out = Path(results).with_name(Path(results).stem + "_summary.csv")
    with out.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["dataset", "ntrain", "repeats", "rmse_p1", "sd_p1",
                         "paper_p1", "gap_p1", "rmse_p05", "sd_p05", "paper_p05",
                         "gap_p05", "mean_p05_minus_p1", "sd_paired_diff", "p05_wins"])
        for key in sorted(pairs, key=lambda k: (k[0] != "SARCOS", k[1])):
            block = pairs[key]
            if block[1].keys() != block[.5].keys() or not block[1]:
                raise ValueError(f"Unpaired observations for {key}")
            seeds = sorted(block[1])
            row = [*key, len(seeds)]
            for power, label in ((1., "rmse_p1"), (.5, "rmse_p05")):
                y = list(block[power].values())
                base = float(table.get(key, {}).get(label, "nan"))
                row.extend([mean(y), stdev(y) if len(y)>1 else None, base, mean(y)-base])
            diff = [block[.5][k] - block[1][k] for k in seeds]
            row.extend([mean(diff), stdev(diff) if len(diff)>1 else None, sum(d<0 for d in diff)])
            writer.writerow(row)
    return out


def append_rows(dst, source):
    """Append new configurations, rejecting any overlapping experiment key."""
    with Path(dst).open(newline="") as f:
        existing = list(csv.reader(f))
    with Path(source).open(newline="") as f:
        incoming = list(csv.reader(f))
    if not incoming or not existing or existing[0] != incoming[0]:
        raise ValueError("Input files have different headers")
    keys = set()
    for row in existing[1:] + incoming[1:]:
        key = (row[0], int(row[1]), int(row[2]), float(row[5]))
        if key in keys:
            raise ValueError(f"Repeated experiment {key}")
        keys.add(key)
    with Path(dst).open("a", newline="") as f:
        csv.writer(f, lineterminator="\n").writerows(incoming[1:])


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path(".cache"))
    parser.add_argument("--octave", default="octave-cli")
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--start", type=int, default=0, help="Index of first seed (base 9500)")
    parser.add_argument("--sizes", type=int, nargs="+", default=[100, 200, 300, 500])
    parser.add_argument("--out", type=Path, default=Path("results/mmtpl_half.csv"))
    parser.add_argument("--validation-only", action="store_true")
    parser.add_argument("--append", action="store_true")
    parser.add_argument("--adaptive", action="store_true")
    parser.add_argument("--reference", type=Path, help="Optional published Table 4 CSV")
    args = parser.parse_args()
    if args.repeats < 1 or min(args.sizes) < 1 or len(set(args.sizes)) != len(args.sizes):
        parser.error("Positive repeats and distinct positive sizes required")
    if args.append and (args.validation_only or not args.out.is_file()):
        parser.error("--append requires an existing test CSV and a non-validation run")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    root = Path(__file__).resolve().parents[1]
    with TemporaryDirectory() as work:
        for name in ("SARCOS", "RF1"):
            xs, ys = load("SARCOS_full" if name == "SARCOS" else name, args.cache)
            assert all(np.array_equal(x, xs[0]) for x in xs)
            # Share a split across tasks. Reuse test and validation rows for
            # every training size, nesting the training subsets within a repeat.
            idx = np.stack([np.random.default_rng(9500 + args.start + i).permutation(len(ys[0]))
                            for i in range(args.repeats)])
            if 400 + max(args.sizes) > idx.shape[1]:
                parser.error("Too few rows to allocate held-out subsets")
            savemat(Path(work) / f"{name}.mat",
                    {"features": xs[0], "targets": np.column_stack(ys),
                     "order": idx[:, :400 + max(args.sizes)] + 1,
                     "sizes": args.sizes})
        output = Path(work) / "new.csv" if args.append else args.out
        env = dict(os.environ, MMTPL_INPUT=work, MMTPL_OUTPUT=str(output.resolve()))
        action = "true" if args.validation_only else "false"
        code = ("addpath('bench'); mmtpl_half_run(getenv('MMTPL_INPUT'),"
                f"getenv('MMTPL_OUTPUT'),{action},{args.start},{int(args.adaptive)});")
        run([args.octave, "--quiet", "--eval", code], check=True, env=env, cwd=root)
        if args.append:
            append_rows(args.out, output)
    if not args.validation_only:
        print(summarize(args.out, args.reference or root / "results/pr_table4.csv"))


if __name__ == "__main__":
    main()
