"""Print every table needed for BENCHMARK_REPORT.md from the CSV files in this folder.

Usage (from the repository root): python experiments/results/make_report_tables.py
All numbers are read from the CSVs or computed from them here.
"""
import csv
from pathlib import Path

R = Path(__file__).resolve().parent
SUBSETS = [10000, 20000, 40000]
EPOCHS = [30, 50, 100]
NIGHT_H = 10.0
VAL_ROW_SECONDS = 114.4  # rerun row of eval_teachers.csv (the 1535.5 s first-run row is excluded)
ORDER = ["baseline", "feature_s", "feature_m", "feature_x", "crosskd_s", "crosskd_m", "crosskd_x",
         "crosskd_feature_s", "crosskd_feature_m", "crosskd_feature_x"]


def read(name):
    p = R / name
    if not p.exists():
        return None
    with open(p, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def fnum(x):
    return float(x) if x not in ("", None) else None


def md(header, rows):
    print("| " + " | ".join(header) + " |")
    print("|" + " --- |" * len(header))
    for r in rows:
        print("| " + " | ".join(str(c) for c in r) + " |")
    print()


# ---------------- eval check
print("## Evaluation check")
published = {"yolo11n.pt": 0.395, "yolo11s.pt": 0.470, "yolo11m.pt": 0.515, "yolo11x.pt": 0.547}
ev = read("eval_teachers.csv")
rows = []
for r in ev:
    m = r["model"]
    rows.append([m, r["batch"], r["map50_95"], published[m], f"{float(r['map50_95']) - published[m]:+.4f}",
                 r["map50"], r["val_seconds"]])
md(["Model", "Batch", "mAP50-95", "Published", "Difference", "mAP50", "Validation time (s)"], rows)
val_n = [float(r["val_seconds"]) for r in ev if r["model"] == "yolo11n.pt" and float(r["val_seconds"]) == VAL_ROW_SECONDS]
assert val_n, "rerun yolo11n row not found in eval_teachers.csv"
VAL = val_n[0]
print(f"val_seconds_yolo11n used in budget = {VAL}\n")

# ---------------- loader
print("## Data loading")
ld = read("loader.csv")
best = max(fnum(r["images_per_sec"]) for r in ld)
md(["Workers", "Cache", "Status", "Images/s", "vs best"],
   [[r["workers"], r["cache"] or "none", r["status"], r["images_per_sec"],
     f"{(fnum(r['images_per_sec']) / best - 1) * 100:+.1f}%"] for r in ld])

# ---------------- speed
print("## Speed and memory (workers=1, batch 16)")
sp = {r["config"]: r for r in read("speed_b16_w1.csv")}
orig_fs = sp["feature_s"]
rer = read("speed_b16_w1_rerun.csv")
rerun_ok = None
if rer is None:
    print("NOTE: speed_b16_w1_rerun.csv does not exist; original feature_s row is used (suspect).")
else:
    cand = [r for r in rer if r["config"] == "feature_s" and r["status"] == "ok"]
    if cand:
        rerun_ok = cand[0]
        sp["feature_s"] = rerun_ok
        print(f"feature_s: rerun {rerun_ok['images_per_sec']} images/s, original {orig_fs['images_per_sec']} "
              f"({(fnum(rerun_ok['images_per_sec']) / fnum(orig_fs['images_per_sec']) - 1) * 100:+.1f}% vs original)")
    else:
        print("NOTE: rerun file has no ok feature_s row; original used.")
base_ips = fnum(sp["baseline"]["images_per_sec"])
rows = []
for c in ORDER:
    r = sp[c]
    ips = fnum(r["images_per_sec"])
    rows.append([c, r["status"], r["batch_used"], r["images_per_sec"], r["sec_per_iter"],
                 r["peak_mem_reserved_gb"], f"{base_ips / ips:.2f}x"])
md(["Config", "Status", "Batch used", "Images/s", "Seconds per batch", "Peak memory reserved (GB)",
    "Slowdown vs baseline"], rows)
print(f"workers=1 baseline images/s = {base_ips}; original feature_s row = {orig_fs['images_per_sec']} "
      f"(slowdown {base_ips / fnum(orig_fs['images_per_sec']):.2f}x)\n")

# ---------------- thermal
print("## Thermal")
th = read("thermal.csv")[0]
t_ips = fnum(th["images_per_sec"])
print(f"baseline at start (speed_b16_w1.csv): {base_ips}; at end (thermal.csv): {t_ips}; "
      f"change: {(t_ips / base_ips - 1) * 100:+.1f}%; status {th['status']}\n")

# ---------------- budget
print("## Budget estimate (workers=1, batch 16)")


def hours(cfg, n, e):
    return (n * e / fnum(sp[cfg]["images_per_sec"]) + e * VAL) / 3600


for c in ORDER:
    print(f"### {c} (hours per run)")
    md(["Subset \\ Epochs"] + [str(e) for e in EPOCHS],
       [[n] + [f"{hours(c, n, e):.1f}" for e in EPOCHS] for n in SUBSETS])
for T in "smx":
    print(f"### Main-plan total, teacher {T}: 3*baseline + feature_{T} + crosskd_{T} + crosskd_feature_{T}")
    tot = lambda n, e: 3 * hours("baseline", n, e) + hours(f"feature_{T}", n, e) + hours(f"crosskd_{T}", n, e) \
        + hours(f"crosskd_feature_{T}", n, e)
    md(["Subset \\ Epochs"] + [f"{e} (h / nights)" for e in EPOCHS],
       [[n] + [f"{tot(n, e):.1f} h / {tot(n, e) / NIGHT_H:.1f}" for e in EPOCHS] for n in SUBSETS])
b2 = [r for r in read("speed_b16.csv") if r["config"] == "baseline"][0]
b2_ips = fnum(b2["images_per_sec"])
print(f"Note: the budget assumes workers=1. A workers=2 baseline was faster ({b2_ips} vs {base_ips} images/s, "
      f"speed_b16.csv vs speed_b16_w1.csv), ratio {b2_ips / base_ips:.2f}x, so these are upper bounds if RAM "
      f"allows more workers in real training.\n")

# ---------------- loss scale
print("## Loss scale (mean of the last 5 rows)")
cols = ["box_loss", "cls_loss", "dfl_loss", "kdcls_loss", "kdbox_loss", "dis_loss"]
rows = []
for cfg, fn in [("crosskd_feature_s", "losses_b16_losses_crosskd_feature_s.csv"),
                ("crosskd_feature_m", "losses_b16_m_losses_crosskd_feature_m.csv")]:
    d = read(fn)
    if d is None:
        print(f"NOTE: {fn} does not exist; no loss row for {cfg}.")
        continue
    last = d[-5:]
    mean = {c: sum(float(r[c]) for r in last) / len(last) for c in cols}
    print(f"{cfg}: rows used have iter = {[r['iter'] for r in last]}")
    rows.append([cfg] + [f"{mean[c]:.3f}" for c in cols] + [
        f"{mean['kdcls_loss'] / mean['cls_loss']:.3f}",
        f"{mean['kdbox_loss'] / mean['dfl_loss']:.3f}",
        f"{mean['dis_loss'] / (mean['box_loss'] + mean['cls_loss'] + mean['dfl_loss']):.3f}"])
md(["Config", "box", "cls", "dfl", "kdcls", "kdbox", "dis", "kdcls/cls", "kdbox/dfl", "dis/(box+cls+dfl)"], rows)

# ---------------- extra checks
print("## Extra checks (workers=1 speed table)")
hi = [(c, sp[c]["peak_mem_reserved_gb"]) for c in ORDER if fnum(sp[c]["peak_mem_reserved_gb"]) > 7.9]
print("Rows with peak_mem_reserved_gb > 7.9:", hi or "none")
print("Max peak_mem_reserved_gb:", max((fnum(sp[c]["peak_mem_reserved_gb"]), c) for c in ORDER))
found = []
for method in ["feature", "crosskd", "crosskd_feature"]:
    pass
for T in "smx":
    group = [c for c in ORDER if c.endswith(f"_{T}")]
    for a in group:
        for b in group:
            if a != b and fnum(sp[a]["sec_per_iter"]) > 2 * fnum(sp[b]["sec_per_iter"]):
                found.append((a, b))
print("Rows more than 2x slower than another config with the same teacher:", found or "none")
print("Max/min sec_per_iter ratio per teacher:")
for T in "smx":
    group = [c for c in ORDER if c.endswith(f"_{T}")]
    s = {c: fnum(sp[c]["sec_per_iter"]) for c in group}
    print(f"  {T}: {max(s.values()) / min(s.values()):.2f}x ({max(s, key=s.get)} vs {min(s, key=s.get)})")
