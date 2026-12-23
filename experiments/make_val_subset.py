"""Sample a fixed validation subset of val2017 for use during training, and write its list and dataset YAML.

The YAML has the same `path` and `names` as the existing subset YAMLs; train is the existing 20k list, val is the new
list. Existing files are never overwritten.

Example:
    python experiments/make_val_subset.py --size 1000 --seed 0
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import yaml

DATA_DIR = Path(__file__).resolve().parent / "data"


def main() -> None:
    """Sample the val subset from the existing full val2017 list and write the list and YAML."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--size", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--stem", default="coco_subset_20000_seed0", help="stem of the existing subset files")
    args = parser.parse_args()

    ref_yaml = yaml.safe_load((DATA_DIR / f"{args.stem}.yaml").read_text(encoding="utf-8"))
    full_val = [x.strip() for x in Path(ref_yaml["val"]).read_text().splitlines() if x.strip()]
    sample = sorted(random.Random(args.seed).sample(full_val, args.size))

    txt, yml = DATA_DIR / f"{args.stem}_val{args.size}.txt", DATA_DIR / f"{args.stem}_val{args.size}.yaml"
    for f in (txt, yml):
        if f.exists():
            raise FileExistsError(f"{f} exists; refusing to overwrite")
    txt.write_text("\n".join(sample) + "\n")
    out = {"path": ref_yaml["path"], "names": ref_yaml["names"], "train": ref_yaml["train"], "val": str(txt)}
    yml.write_text(yaml.safe_dump(out, sort_keys=False, allow_unicode=True), encoding="utf-8")
    print(f"sampled {len(sample)} of {len(full_val)} val images (seed {args.seed})\n{txt}\n{yml}")


if __name__ == "__main__":
    main()
