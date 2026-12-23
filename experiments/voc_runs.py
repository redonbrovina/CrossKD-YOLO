"""Pascal VOC fine-tuning experiment (Ultralytics' built-in VOC.yaml): teacher_x, baseline, crosskd_x, feature_x.

Usage (from the repo root):
    python experiments/voc_runs.py             # run the four trainings in order, each in its own child process
    python experiments/voc_runs.py --dry-run   # only print what would be done (imports neither torch nor ultralytics)

Runs, all with imgsz=640 workers=1 close_mosaic=3 amp=True seed=0 and default loss weights:
    teacher_x : YOLO("yolo11x.pt"), epochs=20, batch=8 (CUDA out of memory -> one retry from scratch with batch=4)
    baseline  : YOLO("yolo11n.pt"), epochs=30, batch=16
    crosskd_x : as baseline + distill_model=<teacher_x last.pt>, distill_method="crosskd"
    feature_x : as baseline + distill_model=<teacher_x last.pt>, distill_method="feature"
After each training, last.pt is validated on VOC.yaml (val split) and one row is appended to
experiments/results/voc_results.csv. Runs that already have a row are skipped; a failed run is retried once
(resuming from last.pt if it still holds optimizer state). Events go to experiments/results/voc_log.txt.
Child mode (internal): python experiments/voc_runs.py --child RUN --batch B [--fresh]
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
RUNS_DIR = ROOT / "experiments" / "runs_voc"
RESULTS = ROOT / "experiments" / "results"
CSV_PATH = RESULTS / "voc_results.csv"
LOG_PATH = RESULTS / "voc_log.txt"
FIELDS = ["run", "epochs", "batch", "train_hours", "mAP50-95", "mAP50", "mAP75", "timestamp"]
WAIT_SECONDS = 60

# name: (weights, epochs, batch, extra train kwargs)
RUNS = {
    "teacher_x": ("yolo11x.pt", 20, 8, {}),
    "baseline": ("yolo11n.pt", 30, 16, {}),
    "crosskd_x": ("yolo11n.pt", 30, 16, {"distill_method": "crosskd"}),
    "feature_x": ("yolo11n.pt", 30, 16, {"distill_method": "feature"}),
}
TEACHER_LAST = RUNS_DIR / "teacher_x" / "weights" / "last.pt"


def now() -> str:
    return datetime.now().strftime("%Y-%m-%dT%H:%M:%S")


def log(msg: str, dry: bool = False) -> None:
    line = f"{now()} {msg}"
    print(line, flush=True)
    if not dry:
        with open(LOG_PATH, "a", encoding="utf-8") as f:
            f.write(line + "\n")


def done_runs() -> set:
    if not CSV_PATH.exists():
        return set()
    with open(CSV_PATH, newline="", encoding="utf-8") as f:
        return {r["run"] for r in csv.DictReader(f) if r.get("run")}


def append_row(row: dict) -> None:
    new = not CSV_PATH.exists()
    with open(CSV_PATH, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        w.writerow(row)


def find_file(name: str) -> str:
    for d in (ROOT, ROOT / "weights"):
        if (d / name).is_file():
            return str(d / name)
    return name


# ---------------------------------------------------------------- child (imports torch/ultralytics)
def child(run: str, batch: int, fresh: bool) -> None:
    """Train (or resume) one run, then validate last.pt on VOC.yaml and write eval.json in the run folder."""
    import torch

    from ultralytics import YOLO

    weights, epochs, _, extra = RUNS[run]
    save_dir = RUNS_DIR / run
    last, meta_path, eval_path = save_dir / "weights" / "last.pt", save_dir / "meta.json", save_dir / "eval.json"
    save_dir.mkdir(parents=True, exist_ok=True)
    if fresh and meta_path.exists():
        meta_path.rename(save_dir / f"meta_before_fresh_{int(time.time())}.json")  # keep, do not delete

    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    prior_s = meta.get("train_seconds", 0.0)
    t0 = time.perf_counter()

    def on_fit_epoch_end(trainer):
        meta_path.write_text(
            json.dumps({"train_seconds": prior_s + time.perf_counter() - t0, "epochs_done": trainer.epoch + 1, "batch": batch})
        )

    finished = False
    if last.exists() and not fresh:
        ckpt = torch.load(last, map_location="cpu", weights_only=False)
        finished = ckpt.get("optimizer") is None
        del ckpt

    if finished:
        print(f"Training already finished ({last}); only the final validation runs", flush=True)
    else:
        if last.exists() and not fresh:
            print(f"Resuming {last}", flush=True)
            model = YOLO(str(last))
            train_kw = dict(resume=True)
        else:
            model = YOLO(find_file(weights))
            train_kw = dict(
                data="VOC.yaml",
                epochs=epochs,
                batch=batch,
                imgsz=640,
                workers=1,
                close_mosaic=3,
                amp=True,
                seed=0,
                project=str(RUNS_DIR),  # absolute: a relative project is placed under runs/detect/
                name=run,
                exist_ok=True,
                **extra,
            )
            if extra:
                train_kw["distill_model"] = str(TEACHER_LAST)
        model.add_callback("on_fit_epoch_end", on_fit_epoch_end)
        model.train(**train_kw)

    torch.cuda.empty_cache()
    m = YOLO(str(last)).val(
        data="VOC.yaml", imgsz=640, batch=batch, workers=1, plots=False, project=str(save_dir), name="val_final", exist_ok=True
    )
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    eval_path.write_text(
        json.dumps(
            {
                "mAP50-95": float(m.box.map),
                "mAP50": float(m.box.map50),
                "mAP75": float(m.box.map75),
                "train_seconds": meta.get("train_seconds", 0.0),
                "batch": batch,
            }
        )
    )
    print(f"VOC validation of {last}: {eval_path.read_text()}", flush=True)


# ---------------------------------------------------------------- parent (no torch/ultralytics)
def run_child(run: str, batch: int, fresh: bool, attempt: int) -> tuple:
    out, err = RESULTS / f"voc_{run}.log", RESULTS / f"voc_{run}.err.log"
    env = dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8")
    cmd = [sys.executable, "experiments/voc_runs.py", "--child", run, "--batch", str(batch)] + (["--fresh"] if fresh else [])
    err_start = err.stat().st_size if err.exists() else 0
    out_start = out.stat().st_size if out.exists() else 0
    log(f"START {run} attempt={attempt} batch={batch} fresh={fresh}")
    t0 = time.time()
    with open(out, "a", encoding="utf-8") as fo, open(err, "a", encoding="utf-8") as fe:
        proc = subprocess.Popen(cmd, cwd=ROOT, stdout=fo, stderr=fe, env=env)
        log(f"PID {run} attempt={attempt} child_pid={proc.pid}")
        code = proc.wait()
    dur = time.time() - t0
    log(f"END {run} attempt={attempt} exit={code} duration={dur / 3600:.3f}h ({dur:.0f}s)")
    new_text = ""
    for p, s in ((err, err_start), (out, out_start)):
        with open(p, "rb") as f:
            f.seek(s)
            new_text += f.read().decode("utf-8", errors="replace")
    return code, "out of memory" in new_text.lower()


def finish_row(run: str) -> bool:
    ev = RUNS_DIR / run / "eval.json"
    if not ev.exists():
        return False
    d = json.loads(ev.read_text())
    _, epochs, _, _ = RUNS[run]
    append_row(
        {
            "run": run,
            "epochs": epochs,
            "batch": d["batch"],
            "train_hours": round(d["train_seconds"] / 3600, 4),
            "mAP50-95": round(d["mAP50-95"], 5),
            "mAP50": round(d["mAP50"], 5),
            "mAP75": round(d["mAP75"], 5),
            "timestamp": now(),
        }
    )
    return True


def run_item(run: str) -> bool:
    _, _, batch, _ = RUNS[run]
    ev = RUNS_DIR / run / "eval.json"
    if ev.exists():  # stale result of an earlier attempt must not be mistaken for this one
        ev.rename(ev.with_name(f"eval_old_{int(time.time())}.json"))
    code, oom = run_child(run, batch, False, 1)
    if code != 0:
        if run == "teacher_x" and oom:
            log("RETRY teacher_x: CUDA out of memory with batch=8 -> from scratch with batch=4")
            code, _ = run_child(run, 4, True, 2)
        else:
            log(f"RETRY {run} (first attempt exit={code})")
            code, _ = run_child(run, batch, False, 2)
    return code == 0 and finish_row(run)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--child", choices=list(RUNS))
    ap.add_argument("--batch", type=int)
    ap.add_argument("--fresh", action="store_true")
    a = ap.parse_args()

    if a.child:
        child(a.child, a.batch, a.fresh)
        return

    if a.dry_run:
        done = done_runs()
        print(f"rows in {CSV_PATH.name}: {sorted(done)}")
        for run, (w, ep, b, extra) in RUNS.items():
            what = "SKIP (row exists)" if run in done else "RUN"
            d = f" distill_model={TEACHER_LAST} distill_method={extra['distill_method']}" if extra else ""
            print(f"{what}: {run}: YOLO({w!r}).train(data='VOC.yaml', epochs={ep}, batch={b}, imgsz=640, workers=1, close_mosaic=3, amp=True, seed=0{d})")
        return

    log(f"VOC QUEUE start pid={os.getpid()}")
    failed = []
    first = True
    for run in RUNS:
        if run in done_runs():
            log(f"SKIPPED {run} (row already in voc_results.csv)")
            continue
        if RUNS[run][3] and "teacher_x" in failed:
            log(f"SKIPPED {run}: teacher_x failed, no teacher weights")
            failed.append(run)
            continue
        if not first:
            log(f"WAIT {WAIT_SECONDS}s before {run}")
            time.sleep(WAIT_SECONDS)
        first = False
        if not run_item(run):
            log(f"FAILED {run}; moving on")
            failed.append(run)
    log(f"VOC QUEUE end failed={failed}")


if __name__ == "__main__":
    main()
