"""One detached queue for the CWD runs on COCO and VisDrone, in balanced rounds. Stdlib only (imports no torch).

Usage (from the repo root):
    python experiments/run_cwd_queue.py              # run the queue
    python experiments/run_cwd_queue.py --dry-run    # only print what would be done

Order, for seed 0, then 1, then 2:
    COCO cwd_x, COCO crosskd_cwd_x, VisDrone cwd_x, VisDrone crosskd_cwd_x
COCO items run `python experiments/train_plan.py --run NAME --seed K`; VisDrone items run
`python experiments/visdrone_runs.py --items NAME:K` (reusing runs_visdrone/teacher_x/weights/last.pt).

NO RESUME. train_plan.py resumes by itself when it finds an unfinished last.pt, so before every COCO item a partial run
folder (no CSV row, training not finished according to meta.json) is renamed to <folder>_failed (never deleted). If an item
fails it is rerun once from scratch (partial folder renamed to _failed first); if it fails again it is recorded and the
queue moves on. Items that already have rows in the results CSV are skipped. Events go to
experiments/results/cwd_queue_log.txt.
"""

import argparse
import csv
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "experiments" / "results"
LOG = RESULTS / "cwd_queue_log.txt"
COCO_CSV = RESULTS / "train_results.csv"
VIS_CSV = RESULTS / "visdrone_results.csv"
COCO_RUNS = ROOT / "experiments" / "runs_train"
VIS_RUNS = ROOT / "experiments" / "runs_visdrone"
COCO_EPOCHS = 20
WAIT_SECONDS = 60

ITEMS = [(ds, name, seed) for seed in (0, 1, 2)
         for ds, name in (("coco", "cwd_x"), ("coco", "crosskd_cwd_x"), ("visdrone", "cwd_x"), ("visdrone", "crosskd_cwd_x"))]


def now() -> str:
    return datetime.now().strftime("%Y-%m-%dT%H:%M:%S")


def log(msg: str, dry: bool = False) -> None:
    line = f"{now()} {msg}"
    print(line, flush=True)
    if not dry:
        with open(LOG, "a", encoding="utf-8") as f:
            f.write(line + "\n")


def rows(path: Path) -> list:
    if not path.exists():
        return []
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def is_done(ds: str, name: str, seed: int) -> bool:
    if ds == "coco":
        return any(r["run"] == name and int(r["seed"]) == seed for r in rows(COCO_CSV))
    got = {r["split"] for r in rows(VIS_CSV) if r["run"] == name and int(r.get("seed") or 0) == seed}
    return {"val", "test"} <= got


def folder(ds: str, name: str, seed: int) -> Path:
    return COCO_RUNS / f"{name}_seed{seed}" if ds == "coco" else VIS_RUNS / (name if seed == 0 else f"{name}_seed{seed}")


def set_aside(d: Path) -> None:
    n, target = 1, d.with_name(d.name + "_failed")
    while target.exists():
        n += 1
        target = d.with_name(f"{d.name}_failed{n}")
    d.rename(target)
    log(f"RENAMED partial folder {d.name} -> {target.name}")


def clear_partial(ds: str, name: str, seed: int) -> None:
    """Make sure the next attempt starts from scratch (nothing for train_plan.py to resume)."""
    d = folder(ds, name, seed)
    if not d.exists():
        return
    if ds == "coco":  # a run whose training finished only needs its final evaluation, which is not a resume
        meta = d / "meta.json"
        if meta.exists() and json.loads(meta.read_text()).get("epochs_done", 0) >= COCO_EPOCHS:
            log(f"NOTE {d.name}: training already finished (meta.json), only the final evaluation will run")
            return
    set_aside(d)


def command(ds: str, name: str, seed: int) -> list:
    if ds == "coco":
        return [sys.executable, "experiments/train_plan.py", "--run", name, "--seed", str(seed)]
    return [sys.executable, "experiments/visdrone_runs.py", "--items", f"{name}:{seed}"]


def run_once(ds: str, name: str, seed: int, attempt: int) -> int:
    tag = f"{ds}_{name}_seed{seed}"
    out, err = RESULTS / f"cwdq_{tag}.log", RESULTS / f"cwdq_{tag}.err.log"
    env = dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8")
    cmd = command(ds, name, seed)
    log(f"START {tag} attempt={attempt} cmd={' '.join(cmd[1:])}")
    t0 = time.time()
    with open(out, "a", encoding="utf-8") as fo, open(err, "a", encoding="utf-8") as fe:
        proc = subprocess.Popen(cmd, cwd=ROOT, stdout=fo, stderr=fe, env=env)
        log(f"PID {tag} attempt={attempt} child_pid={proc.pid}")
        code = proc.wait()
    dur = time.time() - t0
    log(f"END {tag} attempt={attempt} exit={code} duration={dur / 3600:.3f}h ({dur:.0f}s)")
    return code


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    if a.dry_run:
        for ds, name, seed in ITEMS:
            what = "SKIP (results exist)" if is_done(ds, name, seed) else "RUN"
            d = folder(ds, name, seed)
            extra = f" [existing folder {d.name} would be renamed to _failed]" if d.exists() and not is_done(ds, name, seed) else ""
            print(f"{what}: {ds:8s} {name}:{seed}  ->  {' '.join(command(ds, name, seed)[1:])}{extra}")
        return

    log(f"CWD QUEUE start pid={os.getpid()} items={len(ITEMS)}")
    failed, first = [], True
    for ds, name, seed in ITEMS:
        tag = f"{ds}/{name}/seed{seed}"
        if is_done(ds, name, seed):
            log(f"SKIPPED {tag} (results already exist)")
            continue
        if not first:
            log(f"WAIT {WAIT_SECONDS}s before {tag}")
            time.sleep(WAIT_SECONDS)
        first = False
        ok = False
        for attempt in (1, 2):
            clear_partial(ds, name, seed)
            code = run_once(ds, name, seed, attempt)
            if code == 0 and is_done(ds, name, seed):
                ok = True
                break
            log(f"{'RETRY from scratch' if attempt == 1 else 'FAILED twice'} {tag} (exit={code}, results present={is_done(ds, name, seed)})")
        if not ok:
            failed.append(tag)
            log(f"FAILED {tag}; moving on")
    log(f"CWD QUEUE end failed={failed}")


if __name__ == "__main__":
    main()
