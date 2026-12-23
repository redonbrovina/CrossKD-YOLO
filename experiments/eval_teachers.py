# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""Validate pretrained YOLO11 checkpoints on a dataset and record accuracy and wall-clock validation time.

Example:
    python experiments/eval_teachers.py --data coco.yaml --models yolo11n.pt yolo11s.pt yolo11m.pt yolo11x.pt
"""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

from ultralytics import YOLO


def main() -> None:
    """Validate each model once and append one CSV row per model."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default="coco.yaml")
    parser.add_argument("--models", nargs="+", default=["yolo11n.pt", "yolo11s.pt", "yolo11m.pt", "yolo11x.pt"])
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--out", default="experiments/results/eval_teachers.csv")
    args = parser.parse_args()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fields = ["model", "data", "imgsz", "batch", "map50_95", "map50", "val_seconds", "ms_per_image_inference"]
    for name in args.models:
        t0 = time.perf_counter()
        metrics = YOLO(name).val(data=args.data, batch=args.batch, imgsz=args.imgsz, plots=False, verbose=False)
        row = {
            "model": name,
            "data": args.data,
            "imgsz": args.imgsz,
            "batch": args.batch,
            "map50_95": round(float(metrics.box.map), 4),
            "map50": round(float(metrics.box.map50), 4),
            "val_seconds": round(time.perf_counter() - t0, 1),
            "ms_per_image_inference": round(float(metrics.speed["inference"]), 2),
        }
        new = not out.exists()
        with open(out, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            if new:
                w.writeheader()
            w.writerow(row)
        print(row, flush=True)


if __name__ == "__main__":
    main()
