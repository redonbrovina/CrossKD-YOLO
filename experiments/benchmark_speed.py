# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""Measure training speed, peak GPU memory and early loss values for each distillation configuration.

Each configuration runs in its own subprocess (so GPU memory starts clean), trains a YOLO11n student from scratch for
`--warmup` + `--iters` batches, then stops. One row per configuration is appended to `--out` (CSV). With `--log-every`,
mean loss values per window are also written to `<out stem>_losses_<config>.csv`.

Examples:
    python experiments/benchmark_speed.py --data experiments/data/coco_subset_20000_seed0_bench.yaml
    python experiments/benchmark_speed.py --data ... --configs baseline crosskd_s --batch 8
    python experiments/benchmark_speed.py --data ... --configs crosskd_feature_s --iters 1000 --log-every 50
"""

from __future__ import annotations

import argparse
import csv
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

CONFIGS = {
    "baseline": {},
    **{
        f"{method}_{size}": {"distill_model": f"yolo11{size}.pt", "distill_method": method}
        for size in ("s", "m", "x")
        for method in ("feature", "crosskd", "crosskd_feature")
    },
}
FIELDS = [
    "config",
    "status",
    "teacher",
    "method",
    "batch_requested",
    "batch_used",
    "imgsz",
    "workers",
    "cache",
    "iters_timed",
    "sec_per_iter",
    "images_per_sec",
    "peak_mem_reserved_gb",
    "peak_mem_allocated_gb",
    "loss_names",
    "loss_means",
    "gpu",
    "torch",
    "cuda",
    "os",
    "error",
]


def run_one(args: argparse.Namespace) -> dict:
    """Train one configuration for warmup + iters batches inside this process and return its result row."""
    import torch

    from ultralytics.models.yolo.detect import DetectionTrainer

    cfg = CONFIGS[args.one]
    row = {
        "config": args.one,
        "teacher": cfg.get("distill_model", ""),
        "method": cfg.get("distill_method", "none"),
        "batch_requested": args.batch,
        "imgsz": args.imgsz,
        "workers": args.workers,
        "cache": args.cache or "",
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "torch": torch.__version__,
        "cuda": torch.version.cuda or "",
        "os": platform.platform(),
    }
    cuda = torch.cuda.is_available()
    overrides = dict(
        model="yolo11n.yaml",
        data=args.data,
        imgsz=args.imgsz,
        batch=args.batch,
        epochs=1,
        workers=args.workers,
        cache=args.cache or False,
        amp=True,
        plots=False,
        save=False,
        val=False,
        seed=0,
        project=args.project,
        name=args.one,
        exist_ok=True,
        **cfg,
    )
    trainer = DetectionTrainer(overrides=overrides)
    trainer.final_eval = lambda: None  # benchmark only: no final validation
    trainer.validate = lambda: ({}, 0.0)  # stopping mid-epoch would otherwise trigger a validation pass

    state = {"n": 0, "batch": None, "t0": 0.0, "losses": [], "window": [], "log": []}
    target = args.warmup + args.iters

    def sync():
        if cuda:
            torch.cuda.synchronize()

    def on_train_start(tr):
        if cuda:
            torch.cuda.reset_peak_memory_stats()

    def on_train_batch_end(tr):
        if state["batch"] != tr.batch_size:  # first batch, or Ultralytics halved the batch after an out-of-memory error
            state.update(n=0, batch=tr.batch_size, losses=[], window=[], log=[])
        state["n"] += 1
        n = state["n"]
        if n == args.warmup:
            sync()
            state["t0"] = time.perf_counter()
        elif n > args.warmup:
            items = tr.loss_items.detach().float().cpu().tolist()
            state["losses"].append(items)
            state["window"].append(items)
            if args.log_every and len(state["window"]) == args.log_every:
                means = [sum(c) / len(c) for c in zip(*state["window"])]
                state["log"].append({"iter": n, **dict(zip(tr.loss_names, means))})
                state["window"] = []
        if n == target:
            sync()
            elapsed = time.perf_counter() - state["t0"]
            means = [sum(c) / len(c) for c in zip(*state["losses"])]
            row.update(
                iters_timed=args.iters,
                batch_used=tr.batch_size,
                sec_per_iter=round(elapsed / args.iters, 4),
                images_per_sec=round(args.iters * tr.batch_size / elapsed, 2),
                peak_mem_reserved_gb=round(torch.cuda.max_memory_reserved() / 1e9, 3) if cuda else "",
                peak_mem_allocated_gb=round(torch.cuda.max_memory_allocated() / 1e9, 3) if cuda else "",
                loss_names=" ".join(tr.loss_names),
                loss_means=" ".join(f"{v:.4f}" for v in means),
            )
            tr.stop = True

    trainer.add_callback("on_train_start", on_train_start)
    trainer.add_callback("on_train_batch_end", on_train_batch_end)
    trainer.train()

    if "sec_per_iter" not in row:
        row.update(status="too_few_batches", error=f"epoch ended after {state['n']} batches; need {target}")
    else:
        row["status"] = "ok"
    if state["log"]:
        log_path = Path(args.out).with_name(f"{Path(args.out).stem}_losses_{args.one}.csv")
        with open(log_path, "w", newline="") as f:  # one file per config: loss columns differ between methods
            w = csv.DictWriter(f, fieldnames=["iter", *trainer.loss_names])
            w.writeheader()
            w.writerows(state["log"])
    return row


def main() -> None:
    """Parse arguments, then either run one configuration (child) or loop over configurations (parent)."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", required=True, help="dataset YAML, ideally the *_bench.yaml from make_subset.py")
    parser.add_argument("--configs", nargs="+", default=list(CONFIGS), choices=list(CONFIGS), metavar="NAME")
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--cache", default="", choices=["", "ram", "disk"], help="Ultralytics image cache")
    parser.add_argument("--warmup", type=int, default=30, help="batches run before timing starts")
    parser.add_argument("--iters", type=int, default=250, help="batches timed")
    parser.add_argument("--log-every", type=int, default=0, help="also log mean losses every N timed batches")
    parser.add_argument("--out", default="experiments/results/benchmark_speed.csv")
    parser.add_argument("--project", default="experiments/runs_benchmark")
    parser.add_argument("--one", default="", help=argparse.SUPPRESS)  # internal: run a single config in this process
    args = parser.parse_args()

    if args.one:
        try:
            row = run_one(args)
        except Exception as e:  # noqa: BLE001 - any failure becomes a CSV row instead of being lost
            row = {"config": args.one, "status": "error", "error": f"{type(e).__name__}: {e}"[:500]}
        print("BENCHMARK_ROW " + json.dumps(row), flush=True)
        return

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    forward = list(sys.argv[1:])
    if "--configs" in forward:  # drop the parent's --configs list before forwarding the rest to each child
        i = forward.index("--configs") + 1
        while i < len(forward) and not forward[i].startswith("--"):
            forward.pop(i)
        forward.remove("--configs")
    for name in args.configs:
        print(f"\n=== {name} ===", flush=True)
        cmd = [sys.executable, __file__, *forward, "--one", name]
        row = None
        with subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True, errors="replace", bufsize=1) as proc:
            for line in proc.stdout:  # stream the child's output live, and pick out its result row
                if line.startswith("BENCHMARK_ROW "):
                    row = json.loads(line[len("BENCHMARK_ROW ") :])
                else:
                    print(line, end="", flush=True)
        if row is None:
            row = {"config": name, "status": "crashed", "error": f"exit code {proc.returncode}, see console output"}
        new = not out.exists()
        with open(out, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
            if new:
                w.writeheader()
            w.writerow(row)
        print(
            f"-> {row.get('status')}: {row.get('images_per_sec', '')} img/s, {row.get('peak_mem_reserved_gb', '')} GB"
        )


if __name__ == "__main__":
    main()
