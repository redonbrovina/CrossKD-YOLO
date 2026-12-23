"""Run the remaining core training runs one after another, unattended.

Usage (from the repo root):
    python experiments/run_queue.py            # run the queue
    python experiments/run_queue.py --dry-run  # only print what would be done

An item is skipped if train_results.csv already has a row for that run and seed, so the queue can be
restarted at any point. A failed item (non-zero exit) is run once more (train_plan.py resumes from last.pt);
if it fails again it is recorded and the queue moves on.
"""

import argparse
import csv
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "experiments" / "results"
CSV_PATH = RESULTS / "train_results.csv"
QUEUE_LOG = RESULTS / "queue_log.txt"
WAIT_SECONDS = 60

QUEUE = [
    ("baseline", 1),
    ("crosskd_x", 1),
    ("feature_x", 0),
    ("baseline", 2),
    ("crosskd_x", 2),
    ("feature_x", 1),
    ("crosskd_feature_x", 0),
]


def now() -> str:
    return datetime.now().strftime("%Y-%m-%dT%H:%M:%S")


def log(msg: str, dry: bool = False) -> None:
    line = f"{now()} {msg}"
    print(line, flush=True)
    if not dry:
        with open(QUEUE_LOG, "a", encoding="utf-8") as f:
            f.write(line + "\n")


def done_pairs() -> set:
    """(run, seed) pairs that already have a row in train_results.csv."""
    if not CSV_PATH.exists():
        return set()
    with open(CSV_PATH, newline="", encoding="utf-8") as f:
        return {(r["run"], int(r["seed"])) for r in csv.DictReader(f) if r.get("run") and r.get("seed")}


def run_once(name: str, seed: int, attempt: int) -> tuple:
    """Run train_plan.py as a child process, appending stdout/stderr to the per-run logs."""
    out = RESULTS / f"train_{name}_seed{seed}.log"
    err = RESULTS / f"train_{name}_seed{seed}.err.log"
    env = dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8")
    cmd = [sys.executable, "experiments/train_plan.py", "--run", name, "--seed", str(seed)]
    log(f"START {name} seed{seed} attempt={attempt} cmd={' '.join(cmd)}")
    t0 = time.time()
    with open(out, "a", encoding="utf-8") as fo, open(err, "a", encoding="utf-8") as fe:
        proc = subprocess.Popen(cmd, cwd=ROOT, stdout=fo, stderr=fe, env=env)
        log(f"PID {name} seed{seed} attempt={attempt} child_pid={proc.pid}")
        code = proc.wait()
    dur = time.time() - t0
    log(f"END {name} seed{seed} attempt={attempt} exit={code} duration={dur / 3600:.3f}h ({dur:.0f}s)")
    return code, dur


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dry-run", action="store_true", help="only print what would be done")
    parser.add_argument("--items", nargs="+", metavar="NAME:SEED",
                        help="run these items in this order instead of the built-in list, e.g. feature_x:2 crosskd_x:3")
    args = parser.parse_args()
    queue = QUEUE
    if args.items:
        queue = [(i.rsplit(":", 1)[0], int(i.rsplit(":", 1)[1])) for i in args.items]

    if args.dry_run:
        done = done_pairs()
        print(f"rows in {CSV_PATH.name}: {sorted(done)}")
        for name, seed in queue:
            action = "SKIP (row exists)" if (name, seed) in done else "RUN"
            print(f"{action}: python experiments/train_plan.py --run {name} --seed {seed}")
        return

    log(f"QUEUE start pid={os.getpid()} items={len(queue)}")
    failed = []
    first = True
    for name, seed in queue:
        if (name, seed) in done_pairs():
            log(f"SKIPPED {name} seed{seed} (row already in train_results.csv)")
            continue
        if not first:
            log(f"WAIT {WAIT_SECONDS}s before {name} seed{seed}")
            time.sleep(WAIT_SECONDS)
        first = False
        code, _ = run_once(name, seed, 1)
        if code != 0:
            log(f"RETRY {name} seed{seed} (first attempt exit={code})")
            code, _ = run_once(name, seed, 2)
        if code != 0 or (name, seed) not in done_pairs():
            log(f"FAILED {name} seed{seed} (exit={code}, row in csv={(name, seed) in done_pairs()}); moving on")
            failed.append((name, seed))
    log(f"QUEUE end failed={failed}")


if __name__ == "__main__":
    main()
