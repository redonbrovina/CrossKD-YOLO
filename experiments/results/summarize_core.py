"""Summarize the core runs from train_results.csv as Markdown tables (numbers only, no interpretation).

Usage (from the repo root):
    python experiments/results/summarize_core.py            # print the tables
    python experiments/results/summarize_core.py --write    # also write experiments/results/CORE_RESULTS.md
"""

import argparse
import csv
import statistics as st
from collections import OrderedDict
from pathlib import Path

HERE = Path(__file__).resolve().parent
CSV_PATH = HERE / "train_results.csv"
OUT_PATH = HERE / "CORE_RESULTS.md"
METHODS = ["baseline", "crosskd_x", "feature_x", "crosskd_feature_x", "cwd_x", "crosskd_cwd_x"]
COCO = ["AP", "AP50", "AP75", "APs", "APm", "APl"]


def load() -> OrderedDict:
    """Rows of the core methods grouped by method; if a (run, seed) appears twice, the last row wins."""
    last = {}
    with open(CSV_PATH, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["run"] in METHODS:
                last[(r["run"], int(r["seed"]))] = r
    by = OrderedDict((m, []) for m in METHODS)
    for (m, s), r in sorted(last.items(), key=lambda kv: (METHODS.index(kv[0][0]), kv[0][1])):
        by[m].append(r)
    return by


def f(r, k, nd=5):
    return f"{float(r[k]):.{nd}f}"


def md(header, rows):
    out = ["| " + " | ".join(header) + " |", "| " + " | ".join("---" for _ in header) + " |"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def sd(xs):
    return st.stdev(xs) if len(xs) > 1 else None


def fmt(x, nd=5):
    return "n/a" if x is None else f"{x:.{nd}f}"


def build() -> str:
    by = load()
    parts = []

    rows = []
    for m, rs in by.items():
        for r in rs:
            rows.append([m, r["seed"]] + [f(r, k) for k in COCO]
                        + [f(r, "ultralytics_mAP50-95"), f(r, "ultralytics_mAP50"), f(r, "train_hours", 4), f(r, "peak_gpu_mem_gb", 3)])
    parts.append("## Table 1: every run and seed\n\n" + md(
        ["run", "seed"] + COCO + ["ultralytics mAP50-95", "ultralytics mAP50", "train hours", "peak GPU mem (GB)"], rows))

    base = {k: st.mean(float(r[k]) for r in by["baseline"]) for k in COCO} if by["baseline"] else {}
    rows = []
    for m, rs in by.items():
        if not rs:
            continue
        row = [m, len(rs)]
        for k in COCO:
            v = [float(r[k]) for r in rs]
            row.append(f"{st.mean(v):.5f} ± {fmt(sd(v))}")
        rows.append(row)
    parts.append("## Table 2: mean ± sample standard deviation (n-1) over seeds\n\n" + md(["run", "n seeds"] + COCO, rows))

    rows = []
    for m, rs in by.items():
        if not rs:
            continue
        rows.append([m] + [f"{st.mean(float(r[k]) for r in rs) - base[k]:+.5f}" for k in COCO])
    parts.append("## Table 3: difference of the method mean from the baseline mean\n\n" + md(["run"] + COCO, rows))

    rows = []
    bap = [float(r["AP"]) for r in by["baseline"]]
    for m, rs in by.items():
        if m == "baseline" or not rs:
            continue
        mv = [float(r["AP"]) for r in rs]
        rows.append([m, len(mv), len(bap), "yes" if min(mv) > max(bap) else "no", f"{min(mv):.5f}", f"{max(bap):.5f}"])
    parts.append("## Table 4: is every seed above every baseline seed for AP?\n\n" + md(
        ["run", "n seeds", "n baseline seeds", "min(method AP) > max(baseline AP)", "min method AP", "max baseline AP"], rows))

    rows = []
    bh = st.mean(float(r["train_hours"]) for r in by["baseline"])
    for m, rs in by.items():
        if not rs:
            continue
        h = st.mean(float(r["train_hours"]) for r in rs)
        rows.append([m, len(rs), f"{h:.4f}", f"{h / bh:.3f}x"])
    parts.append("## Table 5: mean train hours and slowdown vs baseline\n\n" + md(
        ["run", "n seeds", "mean train hours", "slowdown vs baseline mean"], rows))

    from scipy.stats import ttest_ind

    def ap(m):
        return [float(r["AP"]) for r in by[m]]

    rows = []
    for a, b in [("crosskd_x", "baseline"), ("feature_x", "baseline"), ("crosskd_feature_x", "baseline"),
                 ("crosskd_feature_x", "crosskd_x"), ("cwd_x", "baseline"), ("crosskd_cwd_x", "baseline"),
                 ("crosskd_cwd_x", "crosskd_x"), ("cwd_x", "feature_x")]:
        x, y = ap(a), ap(b)
        p = ttest_ind(x, y, equal_var=False).pvalue
        order = "all seeds of A above all seeds of B" if min(x) > max(y) else (
            "all seeds of B above all seeds of A" if min(y) > max(x) else "no (ranges overlap)")
        rows.append([f"{a} (A) vs {b} (B)", len(x), len(y), f"{st.mean(x):.5f}", f"{st.mean(y):.5f}", f"{p:.4f}", order])
    parts.append("## Table 6: Welch t-test on AP (scipy.stats.ttest_ind, equal_var=False, two-sided)\n\n" + md(
        ["comparison", "n A", "n B", "mean AP A", "mean AP B", "p-value", "every seed of one above every seed of the other"], rows))

    return "\n\n".join(parts) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args()
    text = build()
    print(text)
    if a.write:
        header = ("# Core results\n\nGenerated by `experiments/results/summarize_core.py` from `train_results.csv`. "
                  "AP values are COCO val2017 (faster-coco-eval) on `last.pt`; train hours and peak GPU memory come from "
                  "`meta.json` via the CSV. Standard deviation is the sample standard deviation (n-1); with one seed it is n/a.\n\n")
        OUT_PATH.write_text(header + text, encoding="utf-8")
        print(f"written {OUT_PATH}")


if __name__ == "__main__":
    main()
