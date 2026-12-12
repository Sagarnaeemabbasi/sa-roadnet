"""Build the Kaggle robustness kernel (domain-shift test with corrupted images).

It reuses the trained weights from the output of the training kernel (kernel_sources),
downloads the official RDD2022 again, rebuilds the same deterministic splits, then runs
scripts/robustness.py on the GPU. Analysis runs offline: scripts/robustness_eval.py.

    python kaggle/make_robust_kernel.py --user <kaggle-user> --out <staging dir>
    kaggle kernels push -p <out>/kernel --accelerator NvidiaTeslaT4
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_kernel import CELLS, MODES, RDD_API, RDD_URL  # noqa: E402

ROBUST_CELLS = [
    CELLS[0],
    CELLS[1],
    """wts = sorted(glob.glob("/kaggle/input/**/out/best.pt", recursive=True))
stats = sorted(glob.glob("/kaggle/input/**/out/feature_stats.npz", recursive=True))
print("weights:", wts, "stats:", stats)
sh(f"python scripts/robustness.py --weights {{wts[0]}} --stats {{stats[0]}} --root {{W}}/yolo "
   f"--n-val {n_val} --n-test {n_test} --work /tmp/robust --out {{OUT}} --device 0")
sh(f"ls -la {{OUT}}")
print("total hours:", round((time.time() - T0) / 3600, 2))
""",
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--user", required=True)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--n-val", type=int, default=500)
    ap.add_argument("--n-test", type=int, default=600)
    args = ap.parse_args()
    fmt = dict(mode="robust", url=RDD_URL, api=RDD_API, **MODES["full"], n_val=args.n_val, n_test=args.n_test)
    kdir = args.out / "kernel"
    kdir.mkdir(parents=True, exist_ok=True)
    nb = {"nbformat": 4, "nbformat_minor": 5,
          "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}},
          "cells": [{"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                     "source": c.format(**fmt)} for c in ROBUST_CELLS]}
    (kdir / "sa_roadnet_robust.ipynb").write_text(json.dumps(nb, indent=1))
    (kdir / "kernel-metadata.json").write_text(json.dumps({
        "id": f"{args.user}/sa-roadnet-robust", "title": "sa-roadnet-robust",
        "code_file": "sa_roadnet_robust.ipynb", "language": "python", "kernel_type": "notebook",
        "is_private": True, "enable_gpu": True, "enable_internet": True,
        "dataset_sources": [f"{args.user}/sa-roadnet-code"],
        "kernel_sources": [f"{args.user}/sa-roadnet-train"], "competition_sources": []}, indent=1))
    print("staged robust kernel ->", kdir)


if __name__ == "__main__":
    main()
