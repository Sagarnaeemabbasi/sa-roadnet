"""Build the Kaggle kernel for the Pakistan pothole test (real domain shift, GPU, about 15 min).

    python kaggle/make_pakistan_kernel.py --user <kaggle-user> --out <staging dir>
    kaggle datasets create -p <out>/data --dir-mode zip          (later: datasets version)
    kaggle kernels push -p <out>/kernel --accelerator NvidiaTeslaT4

The data dataset holds data/pakistan/yolo (from scripts/prepare_pakistan.py) plus the final
system: weights/best.pt, feature_stats.npz, self_assessment_cpts.json and configs/tuned.yaml.
"""
import argparse
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

CELLS = [
"""import glob, json, os, shutil, subprocess, time
T0 = time.time()
def sh(cmd):
    print(f"\\n$ {cmd}", flush=True)
    p = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in p.stdout:
        if "\\r" not in line or line.strip().endswith("100%"):
            print(line, end="", flush=True)
    if p.wait() != 0:
        raise RuntimeError(f"command failed ({p.returncode}): {cmd}")

sh("nvidia-smi --query-gpu=name,memory.total --format=csv")
sh('pip install -q "ultralytics>=8.3,<9" pgmpy gpxpy')
init = glob.glob("/kaggle/input/**/sa_roadnet/__init__.py", recursive=True)[0]
shutil.copytree(os.path.dirname(os.path.dirname(init)), "/tmp/sa", dirs_exist_ok=True)
D = os.path.dirname(glob.glob("/kaggle/input/**/sys/best.pt", recursive=True)[0])
os.makedirs("/tmp/sa/weights", exist_ok=True)
for f in ["best.pt", "feature_stats.npz", "self_assessment_cpts.json"]:
    shutil.copy(f"{D}/{f}", "/tmp/sa/weights/")
shutil.copy(f"{D}/tuned.yaml", "/tmp/sa/configs/tuned.yaml")
Y = os.path.dirname(os.path.dirname(glob.glob("/kaggle/input/**/yolo/images/test", recursive=True)[0]))
shutil.copytree(Y, "/tmp/pk", dirs_exist_ok=True)
open("/tmp/pk/pakistan.yaml", "w").write("path: /tmp/pk\\ntrain: images/test\\nval: images/test\\ntest: images/test\\n"
                                         "names: {0: D00, 1: D10, 2: D20, 3: D40}\\n")
os.chdir("/tmp/sa")
OUT = "/kaggle/working/out"; os.makedirs(OUT, exist_ok=True)
print("images:", len(os.listdir("/tmp/pk/images/test")))
""",
"""from ultralytics import YOLO
m = YOLO("weights/best.pt"); res = {}
for sc in (False, True):
    r = m.val(data="/tmp/pk/pakistan.yaml", split="test", imgsz=640, device=0, batch=16, single_cls=sc,
              plots=False, project="/tmp/val", name="single" if sc else "d40", exist_ok=True)
    res["any_damage_class" if sc else "as_D40"] = {"P": float(r.box.mp), "R": float(r.box.mr),
                                                   "mAP50": float(r.box.map50), "mAP50_95": float(r.box.map)}
    print(res, flush=True)
json.dump(res, open(f"{OUT}/val.json", "w"), indent=1)
""",
"""sh(f"python scripts/evaluate.py --weights weights/best.pt --images /tmp/pk/images/test "
   f"--config configs/tuned.yaml --device 0 --out {OUT}/sa")
sh(f"ls -la {OUT} {OUT}/sa")
print("total hours:", round((time.time() - T0) / 3600, 2))
""",
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--user", required=True)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()

    data = args.out / "data"
    if data.exists():
        shutil.rmtree(data)
    shutil.copytree(ROOT / "data" / "pakistan" / "yolo", data / "yolo")
    (data / "sys").mkdir(parents=True)
    for f in ["best.pt", "feature_stats.npz", "self_assessment_cpts.json"]:
        shutil.copy(ROOT / "weights" / f, data / "sys")
    shutil.copy(ROOT / "configs" / "tuned.yaml", data / "sys")
    (data / "dataset-metadata.json").write_text(json.dumps(
        {"title": "sa-roadnet-pakistan", "id": f"{args.user}/sa-roadnet-pakistan",
         "licenses": [{"name": "CC-BY-4.0"}]}))

    kdir = args.out / "kernel"
    kdir.mkdir(parents=True, exist_ok=True)
    nb = {"nbformat": 4, "nbformat_minor": 5,
          "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}},
          "cells": [{"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": c}
                    for c in CELLS]}
    (kdir / "sa_roadnet_pakistan.ipynb").write_text(json.dumps(nb, indent=1))
    (kdir / "kernel-metadata.json").write_text(json.dumps({
        "id": f"{args.user}/sa-roadnet-pakistan-eval", "title": "sa-roadnet-pakistan-eval",
        "code_file": "sa_roadnet_pakistan.ipynb", "language": "python", "kernel_type": "notebook",
        "is_private": True, "enable_gpu": True, "enable_internet": True,
        "dataset_sources": [f"{args.user}/sa-roadnet-code", f"{args.user}/sa-roadnet-pakistan"],
        "kernel_sources": [], "competition_sources": []}, indent=1))
    print("staged ->", args.out)


if __name__ == "__main__":
    main()
