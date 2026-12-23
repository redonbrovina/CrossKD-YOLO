# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""Train one run of the thesis experiment plan, then evaluate last.pt once on the full val2017 and log one CSV row.

Fixed settings: student yolo11n.yaml with an ImageNet backbone (pretrained=yolo11n-cls.pt), 20k COCO subset, validation
on a fixed 1000-image val2017 subset during training, epochs=20, batch=16, imgsz=640, workers=1, close_mosaic=3,
amp=True, default hyperparameters. Only `--seed` changes between seeds.

Examples:
    python experiments/train_plan.py --run baseline --seed 0
    python experiments/train_plan.py --run crosskd_x --seed 0
    python experiments/train_plan.py --run crosskd_x --seed 0 --eval-only
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):  # Windows consoles/log files default to cp1252
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "experiments" / "data"
TRAIN_DATA = DATA_DIR / "coco_subset_20000_seed0_val1000.yaml"  # train = 20k list, val = fixed 1000-image subset
RUNS_DIR = ROOT / "experiments" / "runs_train"
RESULTS_CSV = ROOT / "experiments" / "results" / "train_results.csv"
STUDENT, BACKBONE = "yolo11n.yaml", "yolo11n-cls.pt"

TEACHERS = {"s": "yolo11s.pt", "x": "yolo11x.pt"}
RUNS = {
    "baseline": {},
    "feature_x": {"distill_model": "x", "distill_method": "feature"},
    "crosskd_x": {"distill_model": "x", "distill_method": "crosskd"},
    "crosskd_feature_x": {"distill_model": "x", "distill_method": "crosskd_feature"},
    # CWD (channel-wise distillation); kd_cwd=3.0 and cwd_tau=2.0 are the fixed defaults, not tuned
    "cwd_x": {"distill_model": "x", "distill_method": "cwd"},
    "crosskd_cwd_x": {"distill_model": "x", "distill_method": "crosskd_cwd"},
    # ablations
    "crosskd_s": {"distill_model": "s", "distill_method": "crosskd"},
    "crosskd_x_head2": {"distill_model": "x", "distill_method": "crosskd", "kd_head_idx": 2},
    "crosskd_x_nobox": {"distill_model": "x", "distill_method": "crosskd", "kd_box": 0.0},
    "crosskd_x_nocls": {"distill_model": "x", "distill_method": "crosskd", "kd_cls": 0.0},
    "crosskd_feature_x_dis2": {"distill_model": "x", "distill_method": "crosskd_feature", "dis": 2.0},
}
FIELDS = [
    "run",
    "seed",
    "git_commit",
    "epochs",
    "train_hours",
    "peak_gpu_mem_gb",
    "AP",
    "AP50",
    "AP75",
    "APs",
    "APm",
    "APl",
    "ultralytics_mAP50-95",
    "ultralytics_mAP50",
    "timestamp",
]


def find_file(name: str) -> str:
    """Return the absolute path of a weights file in the repo root or weights/, else the bare name (auto-download)."""
    for d in (ROOT, ROOT / "weights"):
        if (d / name).is_file():
            return str(d / name)
    return name


def git_commit() -> str:
    """Return the short HEAD commit, with '+dirty' if tracked files have uncommitted changes."""
    run = lambda *a: subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True).stdout.strip()  # noqa: E731
    return run("rev-parse", "--short", "HEAD") + ("+dirty" if run("status", "--porcelain", "--untracked-files=no") else "")


def is_finished(last: Path) -> bool:
    """A last.pt that still holds optimizer state is an interrupted run; the final strip_optimizer removes it."""
    import torch

    ckpt = torch.load(last, map_location="cpu", weights_only=False)
    return ckpt.get("optimizer") is None


def train(args, save_dir: Path, meta_path: Path) -> None:
    """Train (or resume) one run and keep train seconds and peak GPU memory in meta.json across sessions."""
    import torch

    from ultralytics import YOLO

    last = save_dir / "weights" / "last.pt"
    cfg = dict(RUNS[args.run])
    if "distill_model" in cfg:
        cfg["distill_model"] = find_file(TEACHERS[cfg["distill_model"]])

    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    prior_s, prior_peak = meta.get("train_seconds", 0.0), meta.get("peak_gpu_mem_gb", 0.0)
    t0 = time.perf_counter()

    def on_train_start(trainer):
        torch.cuda.reset_peak_memory_stats()

    def on_fit_epoch_end(trainer):
        peak = torch.cuda.max_memory_reserved() / 1e9 if torch.cuda.is_available() else 0.0
        meta_path.write_text(
            json.dumps(
                {
                    "train_seconds": prior_s + time.perf_counter() - t0,
                    "peak_gpu_mem_gb": max(prior_peak, peak),
                    "epochs_done": trainer.epoch + 1,
                }
            )
        )

    if last.exists():
        print(f"Resuming {last}", flush=True)
        model = YOLO(str(last))
        train_kw = dict(resume=True)
    else:
        model = YOLO(STUDENT)
        train_kw = dict(
            data=str(args.data),
            epochs=args.epochs,
            batch=16,
            imgsz=args.imgsz,
            workers=1,
            close_mosaic=3,
            amp=True,
            seed=args.seed,
            pretrained=find_file(BACKBONE),
            project=str(save_dir.parent),  # absolute: a relative project is placed under runs/detect/
            name=save_dir.name,
            exist_ok=True,
            **cfg,
        )
    model.add_callback("on_train_start", on_train_start)
    model.add_callback("on_fit_epoch_end", on_fit_epoch_end)
    model.train(**train_kw)


def evaluate(args, last: Path, save_dir: Path) -> dict:
    """Validate last.pt once on the eval dataset with save_json=True and return the official COCO metrics."""
    import torch

    from ultralytics import YOLO
    from ultralytics.data.utils import check_det_dataset

    gc.collect()
    torch.cuda.empty_cache()
    weights = Path(args.weights) if args.weights else last
    eval_dir = save_dir / "final_eval"
    metrics = YOLO(str(weights)).val(
        data=args.eval_data,
        imgsz=args.imgsz,
        batch=16,
        workers=1,
        save_json=True,
        plots=False,
        project=str(save_dir),
        name="final_eval",
        exist_ok=True,
    )
    row = {
        "ultralytics_mAP50-95": round(float(metrics.box.map), 5),
        "ultralytics_mAP50": round(float(metrics.box.map50), 5),
    }
    pred = eval_dir / "predictions.json"
    if not pred.is_file():  # only written for the real COCO val2017 list; coco8 etc. have no official evaluation
        print(f"WARNING: {pred} not written (eval data is not COCO val2017); AP columns left empty", flush=True)
        return row
    from faster_coco_eval import COCO, COCOeval_faster

    data = check_det_dataset(args.eval_data)
    anno = COCO(str(Path(data["path"]) / "annotations" / "instances_val2017.json"))
    val = COCOeval_faster(anno, anno.loadRes(str(pred)), iouType="bbox")
    val.params.imgIds = [int(Path(x.strip()).stem) for x in Path(data["val"]).read_text().splitlines() if x.strip()]
    val.evaluate()
    val.accumulate()
    val.summarize()
    s = val.stats_as_dict
    row.update(AP=s["AP_all"], AP50=s["AP_50"], AP75=s["AP_75"], APs=s["AP_small"], APm=s["AP_medium"], APl=s["AP_large"])
    return {k: round(float(v), 5) if isinstance(v, float) else v for k, v in row.items()}


def append_row(csv_path: Path, row: dict) -> None:
    """Append one row to the results CSV, writing the header if the file is new."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    new = not csv_path.exists()
    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        w.writerow({k: row.get(k, "") for k in FIELDS})


def main() -> None:
    """Parse arguments, train or resume, run the final evaluation and log the row."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", required=True, choices=list(RUNS))
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--eval-only", action="store_true", help="skip training, rerun only the final evaluation")
    # Overrides below exist for the end-to-end test only; the real runs use the defaults.
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--data", default=str(TRAIN_DATA), help="training data YAML")
    parser.add_argument("--eval-data", default="coco.yaml", help="final evaluation dataset")
    parser.add_argument("--runs-dir", default=str(RUNS_DIR))
    parser.add_argument("--results-csv", default=str(RESULTS_CSV))
    parser.add_argument("--weights", default="", help="eval-only: evaluate these weights instead of last.pt")
    args = parser.parse_args()

    save_dir = Path(args.runs_dir).resolve() / f"{args.run}_seed{args.seed}"
    last, meta_path = save_dir / "weights" / "last.pt", save_dir / "meta.json"

    if not args.eval_only:
        if last.exists() and is_finished(last):
            print(f"Training already finished: {last}", flush=True)
        else:
            train(args, save_dir, meta_path)
    if not (last.exists() or args.weights):
        sys.exit(f"{last} not found; nothing to evaluate")

    row = evaluate(args, last, save_dir)
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    row.update(
        run=args.run,
        seed=args.seed,
        git_commit=git_commit(),
        epochs=args.epochs,
        train_hours=round(meta["train_seconds"] / 3600, 4) if "train_seconds" in meta else "",
        peak_gpu_mem_gb=round(meta["peak_gpu_mem_gb"], 3) if "peak_gpu_mem_gb" in meta else "",
        timestamp=datetime.now().isoformat(timespec="seconds"),
    )
    append_row(Path(args.results_csv), row)
    print("RESULT", json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
