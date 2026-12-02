"""Speed, memory and "did anything change?" checks for the ohdeer tool.

    python src/benchmark.py run <photo folder> <out.csv> [ohdeer predict options...]
        runs `ohdeer predict` in this process and reports time, photos/s and peak memory
    python src/benchmark.py compare <reference.csv> <new.csv>
        decisions changed and largest probability difference between two runs

The speed work must not change results: every optimisation is accepted only if
`compare` reports 0 changed decisions against the reference run.
"""

import sys
import time
from pathlib import Path

import pandas as pd

DECISIONS = ["status", "age", "antlers", "class", "needs_review", "n_deer", "n_young", "n_antlered_adult",
             "n_antlerless_adult"]
PROBS = ["prob_young", "prob_antlered"]


def run(folder, out, *options):
    import psutil
    import torch

    from ohdeer.cli import main

    process = psutil.Process()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    code = main(["predict", folder, "--out", out, *options])
    seconds = time.perf_counter() - start
    photos = len(pd.read_csv(out))
    gpu = torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else 0.0
    print(f"BENCHMARK {photos} photos in {seconds:.1f} s = {photos / seconds:.2f} photos/s (incl. model loading) | "
          f"peak GPU {gpu:.2f} GB | process RAM {process.memory_info().rss / 2**30:.2f} GB | options {options}")
    return code


def compare(reference, new):
    a, b = pd.read_csv(reference), pd.read_csv(new)
    x = a.merge(b, on="filename", suffixes=("_ref", "_new"))
    assert len(x) == len(a) == len(b), "different photo sets"
    def text(column):  # empty cells compare equal (pandas: missing != missing)
        return column.astype(object).where(column.notna(), "").astype(str)

    changed = {c: int((text(x[f"{c}_ref"]) != text(x[f"{c}_new"])).sum()) for c in DECISIONS if f"{c}_ref" in x}
    diff = {c: float((x[f"{c}_ref"] - x[f"{c}_new"]).abs().max()) for c in PROBS}
    total = sum(changed.values())
    print(f"COMPARE {len(x)} photos | changed decisions: {total} {changed if total else ''} | "
          f"max prob diff: young {diff['prob_young']:.5f}, antlered {diff['prob_antlered']:.5f}")
    return 0 if total == 0 else 1


if __name__ == "__main__":
    command, args = sys.argv[1], sys.argv[2:]
    sys.exit({"run": run, "compare": compare}[command](*args))
