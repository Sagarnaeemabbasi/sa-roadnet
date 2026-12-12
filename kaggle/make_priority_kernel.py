"""Build the Kaggle kernel that picks items for the priority-agreement study (CPU only).

    python kaggle/make_priority_kernel.py --user <kaggle-user> --out <staging dir>
    kaggle kernels push -p <out>/kernel          (no accelerator: uses no GPU quota)
Then download the output and run scripts/make_priority_sheet.py locally.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_kernel import CELLS, MODES, RDD_API, RDD_URL  # noqa: E402

PRIORITY_CELLS = [
    CELLS[0].replace('sh("nvidia-smi --query-gpu=name,memory.total --format=csv")\n', ""),
    CELLS[1],
    """wts = sorted(glob.glob("/kaggle/input/**/out/best.pt", recursive=True))
print("weights:", wts)
sh(f"python scripts/priority_items.py --weights {{wts[0]}} --images {{W}}/yolo/images/test "
   f"--per-class {per_class} --device cpu --out {{OUT}}/priority")
sh(f"ls {{OUT}}/priority | head")
print("total hours:", round((time.time() - T0) / 3600, 2))
""",
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--user", required=True)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--per-class", type=int, default=15)
    args = ap.parse_args()
    fmt = dict(mode="priority", url=RDD_URL, api=RDD_API, **MODES["full"], per_class=args.per_class)
    kdir = args.out / "kernel"
    kdir.mkdir(parents=True, exist_ok=True)
    nb = {"nbformat": 4, "nbformat_minor": 5,
          "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}},
          "cells": [{"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                     "source": c.format(**fmt)} for c in PRIORITY_CELLS]}
    (kdir / "sa_roadnet_priority.ipynb").write_text(json.dumps(nb, indent=1))
    (kdir / "kernel-metadata.json").write_text(json.dumps({
        "id": f"{args.user}/sa-roadnet-priority", "title": "sa-roadnet-priority",
        "code_file": "sa_roadnet_priority.ipynb", "language": "python", "kernel_type": "notebook",
        "is_private": True, "enable_gpu": False, "enable_internet": True,
        "dataset_sources": [f"{args.user}/sa-roadnet-code"],
        "kernel_sources": [f"{args.user}/sa-roadnet-train"], "competition_sources": []}, indent=1))
    print("staged priority kernel ->", kdir)


if __name__ == "__main__":
    main()
