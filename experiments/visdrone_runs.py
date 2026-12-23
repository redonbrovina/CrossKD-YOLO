"""VisDrone experiment (Ultralytics' built-in VisDrone.yaml): teacher_x, baseline, crosskd_x, feature_x.

Usage (from the repo root):
    python experiments/visdrone_runs.py             # run the four trainings in order, each in its own child process
    python experiments/visdrone_runs.py --dry-run   # only print what would be done (imports neither torch nor ultralytics)
    python experiments/visdrone_runs.py --smoke     # tiny end-to-end test into experiments/runs_check (test CSV, not the real one)
    python experiments/visdrone_runs.py --items baseline:1 crosskd_x:1 feature_x:1   # explicit run:seed list, in this order
    python experiments/visdrone_runs.py --seed 1    # the default run list with seed 1
Seed 0 keeps the folder name <run>; seed K>0 uses <run>_seed<K>. Only `seed` changes between seeds; teacher_x is never
retrained for K>0 (the seed-0 teacher_x last.pt is reused by all students).

Runs, all with data=VisDrone.yaml imgsz=640 workers=1 close_mosaic=10 amp=True seed=0 and default loss weights:
    teacher_x : YOLO("yolo11x.pt"), epochs=30, batch=8 (CUDA out of memory -> rerun from scratch with batch=4)
    baseline  : YOLO("yolo11n.pt"), epochs=50, batch=16
    crosskd_x : as baseline + distill_model=<teacher_x last.pt>, distill_method="crosskd"
    feature_x : as baseline + distill_model=<teacher_x last.pt>, distill_method="feature"
NO RESUME anywhere. If a training fails, its partial folder is renamed (<run>_failed, never deleted) and the run is rerun
once from scratch. A student run does not start unless teacher_x has a finished row in the CSV and its last.pt exists.
After each training (train child), last.pt is evaluated by a separate eval child on split=val and split=test (the
`test:` key of VisDrone.yaml = test-dev, 1610 images); a failed evaluation is retried once WITHOUT retraining. One CSV row per
run and split goes to experiments/results/visdrone_results.csv. Runs whose rows are already in the CSV are skipped.
Events go to experiments/results/visdrone_log.txt.
Children (internal): --child train|eval --run NAME --seed K --batch B
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "experiments" / "results"
FIELDS = ["run", "seed", "split", "epochs", "batch", "train_hours", "peak_gpu_mem_gb", "mAP50-95", "mAP50", "mAP75", "timestamp"]
SPLITS = ["val", "test"]
WAIT_SECONDS = 60

# name: (weights, epochs, batch, extra train kwargs)
RUNS = {
    "teacher_x": ("yolo11x.pt", 30, 8, {}),
    "baseline": ("yolo11n.pt", 50, 16, {}),
    "crosskd_x": ("yolo11n.pt", 50, 16, {"distill_method": "crosskd"}),
    "feature_x": ("yolo11n.pt", 50, 16, {"distill_method": "feature"}),
    # CWD runs: kd_cwd=3.0 and cwd_tau=2.0 are the fixed defaults, not tuned
    "cwd_x": ("yolo11n.pt", 50, 16, {"distill_method": "cwd"}),
    "crosskd_cwd_x": ("yolo11n.pt", 50, 16, {"distill_method": "crosskd_cwd"}),
}

# Settings that --smoke changes (everything is passed on to the child processes through the same flags).
CFG = {
    "runs_dir": ROOT / "experiments" / "runs_visdrone",
    "csv": RESULTS / "visdrone_results.csv",
    "log": RESULTS / "visdrone_log.txt",
    "log_prefix": "visdrone_",
    "smoke": False,
    "epochs": None,  # None = per-run default
    "imgsz": 640,
    "fraction": 1.0,
}


def teacher_last() -> Path:
    return CFG["runs_dir"] / "teacher_x" / "weights" / "last.pt"


def rid(run: str, seed: int) -> str:
    """Folder / log name of a run: <run> for seed 0 (the existing runs), <run>_seed<K> otherwise."""
    return run if seed == 0 else f"{run}_seed{seed}"


def epochs_of(run: str) -> int:
    return CFG["epochs"] or RUNS[run][1]


def now() -> str:
    return datetime.now().strftime("%Y-%m-%dT%H:%M:%S")


def log(msg: str) -> None:
    line = f"{now()} {msg}"
    print(line, flush=True)
    CFG["log"].parent.mkdir(parents=True, exist_ok=True)
    with open(CFG["log"], "a", encoding="utf-8") as f:
        f.write(line + "\n")


def done_rows() -> set:
    """(run, seed, split) triples that already have a row (a row without a seed column counts as seed 0)."""
    if not CFG["csv"].exists():
        return set()
    with open(CFG["csv"], newline="", encoding="utf-8") as f:
        return {(r["run"], int(r.get("seed") or 0), r["split"]) for r in csv.DictReader(f) if r.get("run")}


def run_done(run: str, seed: int = 0) -> bool:
    d = done_rows()
    return all((run, seed, s) in d for s in SPLITS)


def append_row(row: dict) -> None:
    CFG["csv"].parent.mkdir(parents=True, exist_ok=True)
    new = not CFG["csv"].exists()
    with open(CFG["csv"], "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        w.writerow(row)


def find_file(name: str) -> str:
    for d in (ROOT, ROOT / "weights"):
        if (d / name).is_file():
            return str(d / name)
    return name


# ---------------------------------------------------------------- children (import torch/ultralytics)
def child_train(run: str, seed: int, batch: int) -> None:
    """Train one run from scratch (never resume) and keep train seconds and peak GPU memory in meta.json."""
    import torch

    from ultralytics import YOLO

    weights, _, _, extra = RUNS[run]
    save_dir = CFG["runs_dir"] / rid(run, seed)
    meta_path = save_dir / "meta.json"
    save_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    def on_train_start(trainer):
        torch.cuda.reset_peak_memory_stats()

    def on_fit_epoch_end(trainer):
        peak = torch.cuda.max_memory_reserved() / 1e9 if torch.cuda.is_available() else 0.0
        meta_path.write_text(
            json.dumps(
                {
                    "train_seconds": time.perf_counter() - t0,
                    "peak_gpu_mem_gb": peak,
                    "epochs_done": trainer.epoch + 1,
                    "batch": batch,
                }
            )
        )

    kw = dict(
        data="VisDrone.yaml",
        epochs=epochs_of(run),
        batch=batch,
        imgsz=CFG["imgsz"],
        workers=1,
        close_mosaic=10,
        amp=True,
        seed=seed,
        project=str(CFG["runs_dir"]),  # absolute: a relative project is placed under runs/detect/
        name=rid(run, seed),
        exist_ok=True,
        resume=False,
        **extra,
    )
    if CFG["fraction"] < 1.0:
        kw["fraction"] = CFG["fraction"]
    if extra:
        kw["distill_model"] = str(teacher_last())
    model = YOLO(find_file(weights))
    model.add_callback("on_train_start", on_train_start)
    model.add_callback("on_fit_epoch_end", on_fit_epoch_end)
    model.train(**kw)
    meta = json.loads(meta_path.read_text())
    meta["finished"] = True
    meta_path.write_text(json.dumps(meta))


def child_eval(run: str, seed: int, batch: int) -> None:
    """Evaluate last.pt on split=val and split=test of VisDrone.yaml and write eval.json."""
    import torch

    from ultralytics import YOLO

    save_dir = CFG["runs_dir"] / rid(run, seed)
    last = save_dir / "weights" / "last.pt"
    meta = json.loads((save_dir / "meta.json").read_text())
    out = {"batch": meta["batch"], "train_seconds": meta["train_seconds"], "peak_gpu_mem_gb": meta["peak_gpu_mem_gb"]}
    for split in SPLITS:
        torch.cuda.empty_cache()
        m = YOLO(str(last)).val(
            data="VisDrone.yaml",
            split=split,
            imgsz=CFG["imgsz"],
            batch=batch,
            workers=1,
            plots=False,
            project=str(save_dir),
            name=f"eval_{split}",
            exist_ok=True,
        )
        out[split] = {"mAP50-95": float(m.box.map), "mAP50": float(m.box.map50), "mAP75": float(m.box.map75)}
        print(f"VisDrone {split} evaluation of {last}: {out[split]}", flush=True)
    (save_dir / "eval.json").write_text(json.dumps(out))


# ---------------------------------------------------------------- parent (no torch/ultralytics)
def common_flags() -> list:
    f = ["--runs-dir", str(CFG["runs_dir"]), "--results-csv", str(CFG["csv"]), "--log", str(CFG["log"])]
    if CFG["smoke"]:
        f += ["--smoke"]
    return f


def run_child(kind: str, run: str, seed: int, batch: int, attempt: int) -> tuple:
    """Run a child process; return (exit code, whether CUDA out of memory appeared in this child's output)."""
    prefix = CFG["log_prefix"]
    out, err = RESULTS / f"{prefix}{rid(run, seed)}.log", RESULTS / f"{prefix}{rid(run, seed)}.err.log"
    RESULTS.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8")
    cmd = [sys.executable, "experiments/visdrone_runs.py", "--child", kind, "--run", run, "--seed", str(seed), "--batch", str(batch)] + common_flags()
    err_start = err.stat().st_size if err.exists() else 0
    out_start = out.stat().st_size if out.exists() else 0
    log(f"START {rid(run, seed)} {kind} attempt={attempt} batch={batch} seed={seed}")
    t0 = time.time()
    with open(out, "a", encoding="utf-8") as fo, open(err, "a", encoding="utf-8") as fe:
        proc = subprocess.Popen(cmd, cwd=ROOT, stdout=fo, stderr=fe, env=env)
        log(f"PID {rid(run, seed)} {kind} attempt={attempt} child_pid={proc.pid}")
        code = proc.wait()
    dur = time.time() - t0
    log(f"END {rid(run, seed)} {kind} attempt={attempt} exit={code} duration={dur / 3600:.3f}h ({dur:.0f}s)")
    text = ""
    for p, s in ((err, err_start), (out, out_start)):
        with open(p, "rb") as f:
            f.seek(s)
            text += f.read().decode("utf-8", errors="replace")
    return code, "out of memory" in text.lower()


def set_aside(run: str, seed: int) -> None:
    """Rename a partial run folder to <folder>_failed (or _failed2, ...). Never deletes."""
    name = rid(run, seed)
    d = CFG["runs_dir"] / name
    if not d.exists():
        return
    n, target = 1, CFG["runs_dir"] / f"{name}_failed"
    while target.exists():
        n += 1
        target = CFG["runs_dir"] / f"{name}_failed{n}"
    d.rename(target)
    log(f"RENAMED partial folder {d.name} -> {target.name}")


def train_with_retry(run: str, seed: int) -> int:
    """Return the batch size of a finished training, or 0 on failure. Reruns once from scratch, never resumes."""
    batch = RUNS[run][2]
    for attempt in (1, 2):
        if attempt == 2:
            set_aside(run, seed)
        code, oom = run_child("train", run, seed, batch, attempt)
        if code == 0:
            return batch
        if attempt == 1:
            if run == "teacher_x" and oom:
                batch = 4
                log("RETRY teacher_x from scratch with batch=4 (CUDA out of memory)")
            else:
                log(f"RETRY {rid(run, seed)} from scratch, same batch (first attempt exit={code})")
    return 0


def eval_with_retry(run: str, seed: int, batch: int) -> bool:
    ev = CFG["runs_dir"] / rid(run, seed) / "eval.json"
    for attempt in (1, 2):
        if ev.exists():
            ev.rename(ev.with_name(f"eval_old_{int(time.time())}.json"))
        code, _ = run_child("eval", run, seed, batch, attempt)
        if code == 0 and ev.exists():
            d = json.loads(ev.read_text())
            for split in SPLITS:
                append_row(
                    {
                        "run": run,
                        "seed": seed,
                        "split": split,
                        "epochs": epochs_of(run),
                        "batch": d["batch"],
                        "train_hours": round(d["train_seconds"] / 3600, 4),
                        "peak_gpu_mem_gb": round(d["peak_gpu_mem_gb"], 3),
                        "mAP50-95": round(d[split]["mAP50-95"], 5),
                        "mAP50": round(d[split]["mAP50"], 5),
                        "mAP75": round(d[split]["mAP75"], 5),
                        "timestamp": now(),
                    }
                )
            return True
        log(f"RETRY evaluation of {rid(run, seed)} without retraining" if attempt == 1 else f"evaluation of {rid(run, seed)} failed twice")
    return False


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--smoke", action="store_true", help="fraction=0.05 epochs=1 imgsz=320 into experiments/runs_check")
    ap.add_argument("--runs", nargs="+", choices=list(RUNS), help="only these runs, in the order given")
    ap.add_argument("--items", nargs="+", metavar="RUN:SEED", help="explicit run:seed list, in this order (overrides --runs/--seed)")
    ap.add_argument("--seed", type=int, default=0, help="seed for the --runs / default list (default 0)")
    ap.add_argument("--child", choices=["train", "eval"])
    ap.add_argument("--run", choices=list(RUNS))
    ap.add_argument("--batch", type=int)
    ap.add_argument("--runs-dir")
    ap.add_argument("--results-csv")
    ap.add_argument("--log")
    a = ap.parse_args()

    if a.smoke:
        CFG.update(
            smoke=True,
            epochs=1,
            imgsz=320,
            fraction=0.05,
            runs_dir=ROOT / "experiments" / "runs_check" / "visdrone_smoke",
            csv=ROOT / "experiments" / "runs_check" / "visdrone_smoke_results.csv",
            log=ROOT / "experiments" / "runs_check" / "visdrone_smoke_log.txt",
            log_prefix="visdrone_smoke_",
        )
    for key, val in (("runs_dir", a.runs_dir), ("csv", a.results_csv), ("log", a.log)):
        if val:
            CFG[key] = Path(val)

    if a.child:
        (child_train if a.child == "train" else child_eval)(a.run, a.seed, a.batch)
        return

    if a.items:
        order = []
        for it in a.items:
            name, _, k = it.rpartition(":")
            if name not in RUNS or not k.isdigit():
                ap.error(f"bad item {it!r}; expected RUN:SEED with RUN in {list(RUNS)}")
            order.append((name, int(k)))
    else:
        names = a.runs or (["teacher_x", "baseline", "crosskd_x"] if a.smoke else ["teacher_x", "baseline", "crosskd_x", "feature_x"])
        order = [(n, a.seed) for n in names]
    for name, k in order:
        if name == "teacher_x" and k != 0:
            ap.error("teacher_x is never retrained: only teacher_x:0 (already done) is allowed")

    if a.dry_run:
        d = done_rows()
        print(f"rows in {CFG['csv'].name}: {sorted(d)}")
        for run, k in order:
            w, _, b, extra = RUNS[run]
            what = "SKIP (rows exist)" if run_done(run, k) else "RUN"
            dist = f" distill_model={teacher_last()} distill_method={extra['distill_method']}" if extra else ""
            print(
                f"{what}: {rid(run, k)}: YOLO({w!r}).train(data='VisDrone.yaml', epochs={epochs_of(run)}, batch={b}, imgsz={CFG['imgsz']}, "
                f"workers=1, close_mosaic=10, amp=True, seed={k}, resume=False{dist}, name={rid(run, k)!r}) then val on split={SPLITS}"
            )
        return

    log(f"VISDRONE QUEUE start pid={os.getpid()} smoke={CFG['smoke']} items={[rid(r, k) for r, k in order]}")
    failed = []
    first = True
    for run, k in order:
        name = rid(run, k)
        if run_done(run, k):
            log(f"SKIPPED {name} (rows already in {CFG['csv'].name})")
            continue
        if RUNS[run][3]:
            teacher_ok = ("teacher_x", 0, "val") in done_rows() and teacher_last().exists()
            if not teacher_ok:
                log(f"SKIPPED {name}: teacher_x not finished or {teacher_last()} missing")
                failed.append(name)
                continue
        if not first:
            log(f"WAIT {WAIT_SECONDS if not CFG['smoke'] else 5}s before {name}")
            time.sleep(WAIT_SECONDS if not CFG["smoke"] else 5)
        first = False
        batch = train_with_retry(run, k)
        if not batch or not eval_with_retry(run, k, batch):
            log(f"FAILED {name}; moving on")
            failed.append(name)
    log(f"VISDRONE QUEUE end failed={failed}")


if __name__ == "__main__":
    main()
