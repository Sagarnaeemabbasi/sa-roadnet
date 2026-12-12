"""Build the Kaggle dataset + kernel that fine-tunes SA-RoadNet on the labelled Karachi frames (GPU, ~3-4 h).

    python scripts/prepare_karachi.py --zip data/karachi/labelled_yolov8.zip --out data/karachi/yolo
    python kaggle/make_karachi_kernel.py --user <kaggle-user> --out <staging dir> [--hours 3]
    kaggle datasets create -p <out>/data --dir-mode zip        (or: datasets version -p <out>/data -m "...")
    kaggle kernels push -p <out>/kernel --accelerator NvidiaTeslaT4

Dataset <user>/sa-roadnet-karachi = KHI/ (the by-video split from prepare_karachi.py) + sys_960/ (the 960-px
Pakistan system: best.pt, feature_stats.npz, self_assessment_cpts.json, tuned.yaml).
Kernel:
  1. RDD2022 copy (same 1,516-image held-out test as before) and the Pakistan by-video split.
  2. BEFORE: the 960 system as it is (self-assessment learned on RDD2022) evaluated on the Karachi test videos.
  3. Train from the 960 model at 960 px on Karachi train x{repeat} + Pakistan train + 4,000 RDD2022
     (limits forgetting); validation = Karachi val + Pakistan val (local data only, so early stopping
     picks the best model for Karachi).
  4. Detector test: original / 960 / Karachi model on Karachi test, Pakistan test and RDD2022 test.
  5. Self-awareness re-learned from LOCAL reviews: surprise refit on RDD + Pakistan + Karachi train,
     tune + EM on the local validation frames (Karachi val + Pakistan val), then evaluate.py on the three
     test sets.
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_finetune_kernel import RDD_COPY  # noqa: E402
from make_kernel import CELLS, MODES, RDD_API, RDD_URL  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]

BUILD = r'''import random
from pathlib import Path
random.seed(0)
SYS = os.path.dirname(glob.glob("/kaggle/input/**/sys/best.pt", recursive=True)[0])          # original RDD2022 system
S960 = os.path.dirname(glob.glob("/kaggle/input/**/sys_960/best.pt", recursive=True)[0])     # Pakistan 960 system
PK = Path(glob.glob("/kaggle/input/**/yolo/images/test", recursive=True)[0]).parent.parent
KHI = Path(glob.glob("/kaggle/input/**/KHI/images/train", recursive=True)[0]).parent.parent
FT = Path("/tmp/ft")
print("KHI split:", open(KHI / "split.json").read()[:1500])

def group(name):                         # Pakistan video group from the file name, e.g. frame_440
    stem = name.split("_", 1)[1]
    return stem.split("_jpg")[0][:-3]

def link(dst, img, lbl, tag=""):
    (FT / dst / "images").mkdir(parents=True, exist_ok=True)
    (FT / dst / "labels").mkdir(parents=True, exist_ok=True)
    stem = img.stem + tag
    os.symlink(img.resolve(), FT / dst / "images" / (stem + img.suffix))
    if lbl.exists():
        os.symlink(lbl.resolve(), FT / dst / "labels" / (stem + ".txt"))

# Pakistan, split by video as in the earlier fine-tunes
pk = {"test": [], "val": [], "train": []}
for p in sorted((PK / "images" / "test").glob("*.jpg")):
    g = group(p.name)
    pk["test" if g == "frame_440" else "val" if g == "frame_550" else "train"].append(p)
pkl = lambda p: PK / "labels" / "test" / (p.stem + ".txt")
for p in pk["test"]:
    link("pk_test", p, pkl(p))
for p in pk["train"]:
    link("train", p, pkl(p), "_pk")
for p in pk["val"]:
    link("val", p, pkl(p))
# Karachi
for s in ["train", "val", "test"]:
    for p in sorted((KHI / "images" / s).iterdir()):
        lbl = KHI / "labels" / s / (p.stem + ".txt")
        if s == "train":
            for r in range(__REPEAT__):
                link("train", p, lbl, f"_k{r}")
            link("surprise", p, lbl)
        elif s == "val":
            link("val", p, lbl)
        else:
            link("khi_test", p, lbl)
# RDD2022
R = Path(f"{W}/yolo")
rtrain = sorted((R / "images" / "train").iterdir()); random.shuffle(rtrain)
for p in rtrain[:4000]:
    link("train", p, R / "labels" / "train" / (p.stem + ".txt"))
for p in rtrain[4000:5700]:
    link("surprise", p, R / "labels" / "train" / (p.stem + ".txt"))
for p in random.sample(pk["train"], min(300, len(pk["train"]))):
    link("surprise", p, pkl(p))
NAMES = "names: {0: D00, 1: D10, 2: D20, 3: D40}\n"
def yml(name, path, img):
    open(f"/tmp/ft/{name}.yaml", "w").write(f"path: {path}\ntrain: {img}\nval: {img}\ntest: {img}\n{NAMES}")
open("/tmp/ft/ft.yaml", "w").write(f"path: /tmp/ft\ntrain: train/images\nval: val/images\ntest: khi_test/images\n{NAMES}")
yml("khi_test", "/tmp/ft", "khi_test/images"); yml("pk_test", "/tmp/ft", "pk_test/images")
yml("rdd_test", f"{W}/yolo", "images/test")
for d in ["train", "val", "surprise", "khi_test", "pk_test"]:
    print(d, len(list((FT / d / "images").iterdir())))

# BEFORE: the 960 system unchanged (self-assessment learned on RDD2022) on the Karachi test videos
os.makedirs("weights", exist_ok=True)
for f in ["best.pt", "feature_stats.npz", "self_assessment_cpts.json"]:
    shutil.copy(f"{S960}/{f}", "weights/")
shutil.copy(f"{S960}/tuned.yaml", "configs/tuned.yaml")
sh("sed -i 's/^  imgsz: 640/  imgsz: 960/' configs/default.yaml && grep -n imgsz configs/default.yaml")
sh(f"python scripts/evaluate.py --weights weights/best.pt --images /tmp/ft/khi_test/images --config configs/tuned.yaml "
   f"--device 0 --out {OUT}/before_sa_khi_test")
'''

TRAIN = '''IMGSZ = 960
sh(f"python scripts/train.py --data /tmp/ft/ft.yaml --model {{S960}}/best.pt --epochs {epochs} --batch {batch} "
   f"--imgsz {{IMGSZ}} --lr0 0.002 --optimizer SGD --device 0 --workers 4 --project /tmp/runs --name khi --hours {hours}")
best = sorted(glob.glob("/tmp/runs/**/weights/best.pt", recursive=True), key=os.path.getmtime)[-1]
run_dir = os.path.dirname(os.path.dirname(best))
shutil.copy(best, "weights/best.pt")
def save_outputs():
    for f in ["weights/best.pt", "weights/feature_stats.npz", "weights/self_assessment_cpts.json",
              "weights/tuning_report.json", "configs/tuned.yaml"]:
        if os.path.exists(f):
            shutil.copy(f, OUT)
    os.makedirs(f"{{OUT}}/training", exist_ok=True)
    for f in glob.glob(f"{{run_dir}}/*"):
        if os.path.isfile(f):
            shutil.copy(f, f"{{OUT}}/training")
save_outputs()
print("Karachi fine-tuning done at", round((time.time() - T0) / 3600, 2), "h")
'''

EVAL = '''from ultralytics import YOLO
def val(weights, data, tag, imgsz, single=False):
    r = YOLO(weights).val(data=data, split="test", imgsz=imgsz, device=0, batch=16, single_cls=single,
                          plots=False, project="/tmp/val", name=tag, exist_ok=True)
    d = {"P": float(r.box.mp), "R": float(r.box.mr), "mAP50": float(r.box.map50), "mAP50_95": float(r.box.map),
         "imgsz": imgsz}
    if not single:
        d["per_class_mAP50"] = {r.names[int(c)]: float(a) for c, a in zip(r.box.ap_class_index, r.box.ap50)}
    return d
SYSTEMS = {"original": (f"{SYS}/best.pt", 640), "pk960": (f"{S960}/best.pt", 960), "karachi": ("weights/best.pt", 960)}
V = {}
for test in ["khi_test", "pk_test", "rdd_test"]:
    for name, (w, sz) in SYSTEMS.items():
        V[f"{test}_{name}"] = val(w, f"/tmp/ft/{test}.yaml", f"{test}_{name}", sz)
        print(test, name, {k: round(v, 3) for k, v in V[f"{test}_{name}"].items() if isinstance(v, float)})
    V[f"{test}_karachi_any"] = val("weights/best.pt", f"/tmp/ft/{test}.yaml", f"{test}_any", 960, True)
json.dump(V, open(f"{OUT}/val.json", "w"), indent=1)
'''

SA = '''sh("python scripts/fit_surprise.py --weights weights/best.pt --images /tmp/ft/surprise/images --n 2500 --device 0")
save_outputs()
sh("python scripts/tune.py --weights weights/best.pt --images /tmp/ft/val/images --n 5000 --device 0")
if "detector:" not in open("configs/tuned.yaml").read():
    open("configs/tuned.yaml", "a").write("detector:\\n  imgsz: 960\\n")    # so the CLI uses the same size
save_outputs()
for test, imgs, extra in [("khi_test", "/tmp/ft/khi_test/images", ""), ("pk_test", "/tmp/ft/pk_test/images", ""),
                          ("rdd_test", f"{W}/yolo/images/test", "--n 1500")]:
    sh(f"python scripts/evaluate.py --weights weights/best.pt --images {imgs} --config configs/tuned.yaml "
       f"{extra} --device 0 --out {OUT}/sa_{test}")
save_outputs()
sh(f"ls -la {OUT}")
print("total hours:", round((time.time() - T0) / 3600, 2))
'''


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--user", required=True)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--khi", type=Path, default=ROOT / "data" / "karachi" / "yolo")
    ap.add_argument("--sys960", type=Path, default=ROOT / "results" / "finetune_pk960" / "out")
    ap.add_argument("--hours", type=float, default=3.0)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--repeat", type=int, default=4, help="Karachi train frames are repeated this many times")
    ap.add_argument("--slug", default="sa-roadnet-karachi-ft")
    args = ap.parse_args()
    if not (args.khi / "split.json").exists():
        raise SystemExit(f"{args.khi}/split.json missing: run scripts/prepare_karachi.py first")

    data = args.out / "data"
    if data.exists():
        shutil.rmtree(data)
    shutil.copytree(args.khi, data / "KHI")
    (data / "sys_960").mkdir(parents=True)
    for f in ["best.pt", "feature_stats.npz", "self_assessment_cpts.json", "tuned.yaml"]:
        shutil.copy(args.sys960 / f, data / "sys_960")
    (data / "dataset-metadata.json").write_text(json.dumps(
        {"title": "sa-roadnet-karachi", "id": f"{args.user}/sa-roadnet-karachi", "licenses": [{"name": "other"}]}))

    fmt = dict(mode="karachi", url=RDD_URL, api=RDD_API, **MODES["full"])
    known = (Path(__file__).resolve().parent / "rdd_known_test.txt").read_text()
    cells = [CELLS[0].format(**fmt), f"KNOWN = '''{known}'''\n" + RDD_COPY, BUILD.replace("__REPEAT__", str(args.repeat)),
             TRAIN.format(hours=args.hours, epochs=args.epochs, batch=args.batch), EVAL, SA]
    kdir = args.out / "kernel"
    kdir.mkdir(parents=True, exist_ok=True)
    nb = {"nbformat": 4, "nbformat_minor": 5,
          "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}},
          "cells": [{"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": c}
                    for c in cells]}
    (kdir / "sa_roadnet_karachi.ipynb").write_text(json.dumps(nb, indent=1))
    (kdir / "kernel-metadata.json").write_text(json.dumps({
        "id": f"{args.user}/{args.slug}", "title": args.slug,
        "code_file": "sa_roadnet_karachi.ipynb", "language": "python", "kernel_type": "notebook",
        "is_private": True, "enable_gpu": True, "enable_internet": True,
        "dataset_sources": [f"{args.user}/sa-roadnet-code", f"{args.user}/sa-roadnet-pakistan",
                            "aliabdelmenam/rdd-2022", f"{args.user}/sa-roadnet-karachi"],
        "kernel_sources": [], "competition_sources": []}, indent=1))
    print("staged dataset ->", data, "\nstaged kernel  ->", kdir)


if __name__ == "__main__":
    main()
