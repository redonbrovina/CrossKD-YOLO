# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""Check numerically that existing distillation methods are unchanged by later code changes.

The old `distill_model.py` (by default from the commit before CrossKD, e3a538c10) and the current one are used to build
the same distillation method from the same student, the same teacher and the same random seed, and both are run on
the same batch. The script checks that both give bitwise-identical:

- weights after construction (student, projectors, adapters),
- training losses (total and logged copy) and validation losses,
- gradients of every trainable parameter after backward (and that the teacher gets none).

It also checks that `distill_method` defaults to "feature" and maps to `DistillationModel`, and that the built-in
feature distillation still logs only "dis_loss".

Examples:
    python experiments/verify_feature_distill_unchanged.py
    python experiments/verify_feature_distill_unchanged.py --teachers yolo11s.pt yolo11x.pt
    python experiments/verify_feature_distill_unchanged.py --old-ref effbce203 --methods feature crosskd crosskd_feature
    python experiments/verify_feature_distill_unchanged.py --old-file path/to/old/distill_model.py
"""

from __future__ import annotations

import argparse
import importlib.util
import subprocess
import sys
import tempfile
from copy import deepcopy
from pathlib import Path

import cv2
import torch

from ultralytics.cfg import get_cfg
from ultralytics.nn.distill_model import DISTILL_METHODS, DistillationModel
from ultralytics.nn.tasks import DetectionModel
from ultralytics.utils import ASSETS

REPO = Path(__file__).resolve().parents[1]
OLD_COMMIT = "e3a538c10"  # last commit before "Initial implementation of CrossKD"
OLD_PATH = "ultralytics/nn/distill_model.py"


def load_old_module(old_file: str, ref: str):
    """Import an old distill_model.py as a separate module, from a file or from git history."""
    if old_file:
        path = Path(old_file)
    else:
        src = subprocess.run(
            ["git", "--no-optional-locks", "show", f"{ref}:{OLD_PATH}"],
            cwd=REPO,
            check=True,
            capture_output=True,
            text=True,
        ).stdout
        path = Path(tempfile.mkdtemp()) / "distill_model_old.py"
        path.write_text(src, encoding="utf-8")
    # load it inside the ultralytics.nn package so its relative imports (from .tasks ...) resolve
    spec = importlib.util.spec_from_file_location("ultralytics.nn._distill_model_old", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, path


def make_batch(imgsz: int) -> dict:
    """Two copies of bus.jpg with a few hand-placed labels (normalized xywh), enough to exercise every loss term."""
    img = cv2.resize(cv2.imread(str(ASSETS / "bus.jpg")), (imgsz, imgsz))[..., ::-1].copy()
    img = torch.from_numpy(img).permute(2, 0, 1).float().div(255).repeat(2, 1, 1, 1)
    boxes = torch.tensor(
        [[0.50, 0.55, 0.90, 0.60], [0.20, 0.65, 0.15, 0.50], [0.80, 0.65, 0.15, 0.50], [0.35, 0.70, 0.12, 0.45]]
    )
    return {
        "img": img,
        "cls": torch.tensor([[5.0], [0.0], [0.0], [0.0]]),  # bus, person, person, person
        "bboxes": boxes,
        "batch_idx": torch.tensor([0.0, 0.0, 1.0, 1.0]),
    }


def max_diff(a: torch.Tensor, b: torch.Tensor) -> float:
    """Largest absolute element difference between two tensors."""
    return (a.float() - b.float()).abs().max().item()


def compare(old_cls, new_cls, method: str, teacher: str, student_yaml: str, imgsz: int, seed: int) -> list[str]:
    """Build the old and new model identically, compare weights, losses and gradients, and return the failures."""
    failures = []
    args = get_cfg(overrides={"imgsz": imgsz, "distill_model": teacher, "distill_method": method})

    torch.manual_seed(seed)
    base_student = DetectionModel(student_yaml, verbose=False)
    models = {}
    for name, cls in (("old", old_cls), ("new", new_cls)):
        student = deepcopy(base_student)
        student.args = args
        torch.manual_seed(seed + 1)  # projector/adapter init draws from the RNG: make both draws identical
        models[name] = cls(
            teacher_model=REPO / teacher if (REPO / teacher).exists() else teacher, student_model=student
        )
    old, new = models["old"], models["new"]

    old_sd, new_sd = old.state_dict(), new.state_dict()
    if old_sd.keys() != new_sd.keys():
        failures.append(f"different parameters/buffers: {sorted(old_sd.keys() ^ new_sd.keys())[:5]}")
    for k in sorted(old_sd.keys() & new_sd.keys()):
        if not torch.equal(old_sd[k], new_sd[k]):
            failures.append(f"{k} differs after construction (max diff {max_diff(old_sd[k], new_sd[k]):.3e})")
    old_names = tuple(getattr(old, "distill_loss_names", ("dis_loss",)))  # pre-CrossKD code logged only dis_loss
    if old_names != tuple(new.distill_loss_names):
        failures.append(f"loss names differ: {old_names} vs {new.distill_loss_names}")

    batch = make_batch(imgsz)

    # training mode: total loss (used for backward) and detached copy (logged)
    results = {}
    for name, model in models.items():
        model.train()
        loss, loss_items = model.loss(deepcopy(batch))
        loss.sum().backward()
        grads = {k: p.grad.clone() for k, p in model.named_parameters() if p.grad is not None}
        if any(k.startswith("teacher_model.") for k in grads):
            failures.append(f"[{name}] the teacher received gradients")
        results[name] = (loss.detach(), loss_items.detach(), grads)

    (lo, io, go), (ln, in_, gn) = results["old"], results["new"]
    print(f"  train loss old: {[round(x, 6) for x in lo.tolist()]}")
    print(f"  train loss new: {[round(x, 6) for x in ln.tolist()]}")
    for label, a, b in (("train loss", lo, ln), ("logged train loss", io, in_)):
        if a.shape != b.shape or not torch.equal(a, b):
            failures.append(f"{label} differs: old {a.tolist()} vs new {b.tolist()}")
    if (lo[3:] == 0).any():
        failures.append("a distillation loss is zero, so this check would be vacuous")
    if go.keys() != gn.keys():
        failures.append(f"different parameters received gradients ({len(go)} old vs {len(gn)} new)")
    common = go.keys() & gn.keys()
    worst = max((max_diff(go[k], gn[k]) for k in common), default=0.0)
    n_unequal = sum(not torch.equal(go[k], gn[k]) for k in common)
    print(f"  gradients compared: {len(common)}, not bitwise equal: {n_unequal}, max diff: {worst:.3e}")
    if n_unequal:
        failures.append(f"{n_unequal} gradient tensors differ (max diff {worst:.3e})")

    # validation mode: regular losses plus a zero for every distillation loss name
    with torch.no_grad():
        vo = old.eval().loss(deepcopy(batch))
        vn = new.eval().loss(deepcopy(batch))
    for label, a, b in (("val loss", vo[0], vn[0]), ("logged val loss", vo[1], vn[1])):
        if a.shape != b.shape or not torch.equal(a, b):
            failures.append(f"{label} differs: old {a.tolist()} vs new {b.tolist()}")
    return failures


def main() -> int:
    """Run the comparison for each method and teacher and print PASS or FAIL."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--teachers", nargs="+", default=["yolo11s.pt"], help="teacher checkpoints to test")
    parser.add_argument("--methods", nargs="+", default=["feature"], help="methods to compare; must exist in old code")
    parser.add_argument("--student", default="yolo11n.yaml")
    parser.add_argument("--imgsz", type=int, default=320)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--old-ref", default=OLD_COMMIT, help="git commit to read the old distill_model.py from")
    parser.add_argument("--old-file", default="", help="old distill_model.py to use instead of --old-ref")
    args = parser.parse_args()

    torch.use_deterministic_algorithms(True)
    old_module, old_path = load_old_module(args.old_file, args.old_ref)
    old_methods = getattr(old_module, "DISTILL_METHODS", {"feature": old_module.DistillationModel})
    print(f"old code: {old_path}")
    print(f"new code: {sys.modules[DistillationModel.__module__].__file__}")

    failures = []
    if get_cfg().distill_method != "feature":
        failures.append(f"default distill_method is {get_cfg().distill_method!r}, not 'feature'")
    if DISTILL_METHODS.get("feature") is not DistillationModel:
        failures.append("distill_method='feature' does not map to DistillationModel")
    if tuple(DistillationModel.distill_loss_names) != ("dis_loss",):
        failures.append(f"feature distillation loss names changed: {DistillationModel.distill_loss_names}")

    for method in args.methods:
        if method not in old_methods:
            failures.append(f"method {method!r} does not exist in the old code")
            continue
        for teacher in args.teachers:
            print(f"method {method}, teacher {teacher}, student {args.student}, imgsz {args.imgsz}, CPU")
            new_cls = DISTILL_METHODS[method]
            fails = compare(old_methods[method], new_cls, method, teacher, args.student, args.imgsz, args.seed)
            failures += [f"[{method}, {teacher}] {f}" for f in fails]

    methods = ", ".join(args.methods)
    print("\n" + (f"PASS: {methods} numerically identical to the old code" if not failures else "FAIL"))
    for f in failures:
        print(f"  - {f}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
