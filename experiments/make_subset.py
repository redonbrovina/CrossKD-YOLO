# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""Build a fixed, seeded COCO train subset and a tiny val list, and write dataset YAMLs that point at them.

Examples:
    python experiments/make_subset.py --size 20000 --seed 0
    python experiments/make_subset.py --size 10000 --seed 0 --tiny-val 64
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

from ultralytics.data.utils import IMG_FORMATS, check_det_dataset
from ultralytics.utils import YAML

OUT_DIR = Path(__file__).resolve().parent / "data"


def list_images(source: str | list) -> list[str]:
    """Return absolute image paths from a dataset split given as a .txt list, a directory, or a list of either."""
    if isinstance(source, (list, tuple)):
        return [p for s in source for p in list_images(s)]
    p = Path(source)
    if p.is_file():  # .txt list; lines starting with './' are relative to the list's folder
        lines = [x.strip() for x in p.read_text().splitlines() if x.strip()]
        return [str((p.parent / x[2:]).resolve()) if x.startswith("./") else str(Path(x).resolve()) for x in lines]
    if p.is_dir():
        return sorted(str(f.resolve()) for f in p.rglob("*") if f.suffix[1:].lower() in IMG_FORMATS)
    raise FileNotFoundError(f"Dataset split not found: {source}")


def main() -> None:
    """Sample the subset, write the image lists and the two dataset YAMLs, and print their paths."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default="coco.yaml", help="source dataset YAML (downloads COCO if missing)")
    parser.add_argument("--size", type=int, default=20000, help="number of train images in the subset")
    parser.add_argument("--seed", type=int, default=0, help="random seed for the subset")
    parser.add_argument("--tiny-val", type=int, default=64, help="val images in the benchmark-only YAML")
    args = parser.parse_args()

    data = check_det_dataset(args.data)
    train, val = list_images(data["train"]), list_images(data["val"])
    if args.size > len(train):
        raise ValueError(f"--size {args.size} is larger than the train split ({len(train)} images)")
    subset = sorted(random.Random(args.seed).sample(train, args.size))
    tiny = sorted(random.Random(args.seed).sample(val, min(args.tiny_val, len(val))))

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    stem = f"{Path(args.data).stem}_subset_{args.size}_seed{args.seed}"
    lists = {
        "train": OUT_DIR / f"{stem}_train.txt",
        "val": OUT_DIR / f"{stem}_val.txt",
        "tiny": OUT_DIR / f"{stem}_tinyval.txt",
    }
    lists["train"].write_text("\n".join(subset) + "\n")
    lists["val"].write_text("\n".join(val) + "\n")
    lists["tiny"].write_text("\n".join(tiny) + "\n")

    base = {"path": str(data["path"]), "names": data["names"]}
    full_yaml, bench_yaml = OUT_DIR / f"{stem}.yaml", OUT_DIR / f"{stem}_bench.yaml"
    YAML.save(full_yaml, {**base, "train": str(lists["train"]), "val": str(lists["val"])})
    YAML.save(bench_yaml, {**base, "train": str(lists["train"]), "val": str(lists["tiny"])})
    print(f"train subset: {len(subset)} of {len(train)} images, val: {len(val)}, tiny val: {len(tiny)}")
    print(f"training/eval YAML:  {full_yaml}")
    print(f"benchmark-only YAML: {bench_yaml}")


if __name__ == "__main__":
    main()
