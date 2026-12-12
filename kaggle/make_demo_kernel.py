"""Build the Kaggle kernel for the CLI demo on Pakistani pothole videos (GPU, about 15 min).

Runs `python -m sa_roadnet run <video>` for every video with two systems:
  orig = RDD2022 system (weights/ + configs/tuned.yaml)
  ft   = Pakistan fine-tuned system (results/finetune_pk/out)
and saves each system's outputs/ folder (report.md/.json/.csv, heatmaps, review queue).

    python kaggle/make_demo_kernel.py --user <kaggle-user> --out <staging dir>
    kaggle datasets create -p <out>/data --dir-mode zip
    kaggle kernels push -p <out>/kernel --accelerator NvidiaTeslaT4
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
DATA = os.path.dirname(os.path.dirname(glob.glob("/kaggle/input/**/sys_ft/best.pt", recursive=True)[0]))
VIDEOS = sorted(glob.glob(f"{DATA}/videos/*.mp4"))
print("videos:", [os.path.basename(v) for v in VIDEOS])
os.chdir("/tmp/sa")
OUT = "/kaggle/working/out"; os.makedirs(OUT, exist_ok=True)
""",
"""summary = {}
for name in ["orig", "ft"]:
    D = f"{DATA}/sys_{name}"
    os.makedirs("weights", exist_ok=True)
    for f in ["best.pt", "feature_stats.npz", "self_assessment_cpts.json"]:
        shutil.copy(f"{D}/{f}", "weights/")
    shutil.copy(f"{D}/tuned.yaml", "configs/tuned.yaml")
    shutil.rmtree("outputs", ignore_errors=True)
    summary[name] = {}
    for v in VIDEOS:
        t = time.time()
        sh(f'python -m sa_roadnet run "{v}" --device 0 --road-class Street')
        rep = sorted(glob.glob("outputs/*/report.json"), key=os.path.getmtime)[-1]
        summary[name][os.path.basename(v)] = {**json.load(open(rep))["summary"], "run_dir": os.path.dirname(rep),
                                              "wall_s": round(time.time() - t, 1)}
    shutil.copytree("outputs", f"{OUT}/{name}", dirs_exist_ok=True)
json.dump(summary, open(f"{OUT}/demo_summary.json", "w"), indent=1, default=str)
for name, s in summary.items():
    for v, r in s.items():
        print(name, v, {k: r.get(k) for k in ["reported", "deferred_to_human", "priority_counts", "baseline_reports_conf_0.25"]})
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
    shutil.copytree(ROOT / "data" / "pakistan" / "videos", data / "videos")
    systems = {"orig": (ROOT / "weights", ROOT / "configs" / "tuned.yaml"),
               "ft": (ROOT / "results" / "finetune_pk" / "out", ROOT / "results" / "finetune_pk" / "out" / "tuned.yaml")}
    for name, (wdir, tuned) in systems.items():
        d = data / f"sys_{name}"
        d.mkdir(parents=True)
        for f in ["best.pt", "feature_stats.npz", "self_assessment_cpts.json"]:
            shutil.copy(wdir / f, d)
        shutil.copy(tuned, d / "tuned.yaml")
    (data / "dataset-metadata.json").write_text(json.dumps(
        {"title": "sa-roadnet-demo", "id": f"{args.user}/sa-roadnet-demo", "licenses": [{"name": "CC-BY-4.0"}]}))

    kdir = args.out / "kernel"
    kdir.mkdir(parents=True, exist_ok=True)
    nb = {"nbformat": 4, "nbformat_minor": 5,
          "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}},
          "cells": [{"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": c}
                    for c in CELLS]}
    (kdir / "sa_roadnet_demo.ipynb").write_text(json.dumps(nb, indent=1))
    (kdir / "kernel-metadata.json").write_text(json.dumps({
        "id": f"{args.user}/sa-roadnet-cli-demo", "title": "sa-roadnet-cli-demo",
        "code_file": "sa_roadnet_demo.ipynb", "language": "python", "kernel_type": "notebook",
        "is_private": True, "enable_gpu": True, "enable_internet": True,
        "dataset_sources": [f"{args.user}/sa-roadnet-code", f"{args.user}/sa-roadnet-demo"],
        "kernel_sources": [], "competition_sources": []}, indent=1))
    print("staged ->", args.out)


if __name__ == "__main__":
    main()
