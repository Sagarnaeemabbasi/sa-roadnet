"""Build the Kaggle kernel that fine-tunes SA-RoadNet on Pakistani potholes (GPU, about 3 h).

    python kaggle/make_finetune_kernel.py --user <kaggle-user> --out <staging dir> [--hours 2.0]
    kaggle kernels push -p <out>/kernel --accelerator NvidiaTeslaT4

Data: RDD2022 from the public Kaggle copy aliabdelmenam/rdd-2022 (figshare answers 403 to Kaggle);
its test set = the 1,516 images known to be in OUR original test split (kaggle/rdd_known_test.txt,
collected from our evaluation rows), class ids mapped by agreement with our model; plus the
Pakistan pothole set (dataset <user>/sa-roadnet-pakistan, from scripts/prepare_pakistan.py).
Pakistan split BY VIDEO (file-name groups frame_440 / 550 / 66x / 77x), because the original random
split puts near-identical consecutive frames in train and test:  test = frame_440, val = frame_550,
train = the rest. Train mix = 8,000 RDD2022 train images + Pakistan train x3 (so forgetting is
limited); val = 1,000 RDD2022 val + Pakistan val. Starts from our YOLOv8s best.pt (MC dropout kept),
SGD lr0 0.002. Afterwards: surprise refit, tune + EM on the mixed val, evaluation on both test sets,
plus the ORIGINAL model on the same Pakistan test split for a fair before/after comparison.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_kernel import CELLS, MODES, RDD_API, RDD_URL  # noqa: E402

RDD_COPY = r'''# RDD2022 from the public Kaggle copy aliabdelmenam/rdd-2022 (figshare now returns 403 to Kaggle).
# Its own split is ignored. TEST = the images known to be in OUR original test split (names from our
# evaluation rows), so forgetting is measured on images the original model never trained on; they are
# excluded from fine-tuning. Class ids of the copy are mapped to ours by agreement with our model.
import random, numpy as np
from pathlib import Path
from ultralytics import YOLO
random.seed(0)
KNOWN_TEST = set(KNOWN.split())
SYS = os.path.dirname(glob.glob("/kaggle/input/**/sys/best.pt", recursive=True)[0])
C = Path(glob.glob("/kaggle/input/**/RDD_SPLIT", recursive=True)[0])
items = {}
for lbl in C.glob("*/labels/*.txt"):
    img = lbl.parent.parent / "images" / (lbl.stem + ".jpg")
    if img.exists():
        items[img.name] = (img, lbl)
print("copy images with labels:", len(items), "known test found:", len(KNOWN_TEST & set(items)))
from collections import Counter, defaultdict
hist = Counter(l.split()[0] for _, lb in items.values() for l in lb.read_text().splitlines() if l.strip())
print("copy class-id histogram:", dict(hist))

def boxes(lines, w, h):
    out = []
    for l in lines:
        c, x, y, bw, bh = l.split()[:5]
        x, y, bw, bh = map(float, (x, y, bw, bh))
        out.append((c, [(x - bw / 2) * w, (y - bh / 2) * h, (x + bw / 2) * w, (y + bh / 2) * h]))
    return out

def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - ix * iy
    return ix * iy / u if u > 0 else 0

m = YOLO(f"{SYS}/best.pt")
agree = defaultdict(Counter)
probe = random.sample([k for k in items if k not in KNOWN_TEST], 1500)
for k in probe:
    img, lbl = items[k]
    r = m.predict(str(img), imgsz=640, conf=0.3, device=0, verbose=False)[0]
    h, w = r.orig_shape
    pb = r.boxes.xyxy.cpu().numpy(); pc = r.boxes.cls.cpu().numpy().astype(int)
    for c, b in boxes([l for l in lbl.read_text().splitlines() if l.strip()], w, h):
        ious = [iou(b, p) for p in pb]
        if ious and max(ious) >= 0.5:
            agree[c][m.names[pc[int(np.argmax(ious))]]] += 1
best_for = {}                                  # our class -> (matches, copy id); one copy id per class
for c, cnt in sorted(agree.items()):
    top, n = cnt.most_common(1)[0]
    share = n / sum(cnt.values())
    print(f"copy id {c}: matched {sum(cnt.values())}, -> {top} ({share:.0%})", dict(cnt))
    if n >= 20 and share >= 0.6 and n > best_for.get(top, (0, None))[0]:
        best_for[top] = (n, c)
MAP = {c: ["D00", "D10", "D20", "D40"].index(t) for t, (n, c) in best_for.items()}
print("mapping copy id -> ours:", MAP, "(other copy ids are dropped)")
assert sorted(MAP.values()) == [0, 1, 2, 3], "class mapping unclear, stopping"

R = Path(f"{W}/yolo")
others = sorted(k for k in items if k not in KNOWN_TEST); random.shuffle(others)
parts = {"test": sorted(KNOWN_TEST & set(items)), "val": others[:1000], "train": others[1000:]}
for split, names in parts.items():
    (R / "images" / split).mkdir(parents=True, exist_ok=True); (R / "labels" / split).mkdir(parents=True, exist_ok=True)
    for k in names:
        img, lbl = items[k]
        lines = [l.split() for l in lbl.read_text().splitlines() if l.strip()]
        keep = [" ".join([str(MAP[l[0]])] + l[1:5]) for l in lines if l[0] in MAP]
        os.symlink(img, R / "images" / split / k)
        (R / "labels" / split / (img.stem + ".txt")).write_text("\n".join(keep))
print({s: len(v) for s, v in parts.items()})
'''

BUILD = r'''import random
from pathlib import Path
random.seed(0)
SYS = os.path.dirname(glob.glob("/kaggle/input/**/sys/best.pt", recursive=True)[0])
PK = Path(glob.glob("/kaggle/input/**/yolo/images/test", recursive=True)[0]).parent.parent
FT = Path("/tmp/ft")

def group(name):                         # video group from the file name, e.g. frame_440 / frame_771
    stem = name.split("_", 1)[1]         # drop train_/valid_/test_ prefix added by prepare_pakistan.py
    return stem.split("_jpg")[0][:-3]

def link(dst, img, lbl, tag=""):
    (FT / dst / "images").mkdir(parents=True, exist_ok=True)
    (FT / dst / "labels").mkdir(parents=True, exist_ok=True)
    stem = img.stem + tag
    os.symlink(img.resolve(), FT / dst / "images" / (stem + img.suffix))
    if lbl.exists():
        os.symlink(lbl.resolve(), FT / dst / "labels" / (stem + ".txt"))

pk_imgs = sorted((PK / "images" / "test").glob("*.jpg"))
split = {"test": [], "val": [], "train": []}
for p in pk_imgs:
    g = group(p.name)
    split["test" if g == "frame_440" else "val" if g == "frame_550" else "train"].append(p)
print({k: len(v) for k, v in split.items()})
for k, v in split.items():
    for p in v:
        lbl = PK / "labels" / "test" / (p.stem + ".txt")
        link(f"pk_{k}", p, lbl)
        if k == "train":
            for r in range(3):
                link("train", p, lbl, f"_pk{r}")
        if k == "val":
            link("val", p, lbl)
R = Path(f"{W}/yolo")
rtrain = sorted((R / "images" / "train").iterdir()); random.shuffle(rtrain)
rval = sorted((R / "images" / "val").iterdir()); random.shuffle(rval)
for p in rtrain[:8000]:
    link("train", p, R / "labels" / "train" / (p.stem + ".txt"))
for p in rval[:1000]:
    link("val", p, R / "labels" / "val" / (p.stem + ".txt"))
for p in rtrain[8000:9700]:
    link("surprise", p, R / "labels" / "train" / (p.stem + ".txt"))
for p in random.sample(split["train"], min(300, len(split["train"]))):
    link("surprise", p, PK / "labels" / "test" / (p.stem + ".txt"))
NAMES = "names: {0: D00, 1: D10, 2: D20, 3: D40}\n"
open("/tmp/ft/ft.yaml", "w").write(f"path: /tmp/ft\ntrain: train/images\nval: val/images\ntest: pk_test/images\n{NAMES}")
open("/tmp/ft/pk_test.yaml", "w").write(f"path: /tmp/ft\ntrain: pk_test/images\nval: pk_test/images\ntest: pk_test/images\n{NAMES}")
open("/tmp/ft/rdd_test.yaml", "w").write(f"path: {W}/yolo\ntrain: images/test\nval: images/test\ntest: images/test\n{NAMES}")
for d in ["train", "val", "surprise", "pk_train", "pk_val", "pk_test"]:
    print(d, len(list((FT / d / "images").iterdir())))
'''

TRAIN = '''START = {start}
IMGSZ = {imgsz}
print("start weights:", START, "imgsz:", IMGSZ)
sh(f"python scripts/train.py --data /tmp/ft/ft.yaml --model {{START}} --epochs {epochs} --batch {batch} --imgsz {{IMGSZ}} "
   f"--lr0 0.002 --optimizer SGD --device 0 --workers 4 --project /tmp/runs --name ft --hours {hours}")
best = sorted(glob.glob("/tmp/runs/**/weights/best.pt", recursive=True), key=os.path.getmtime)[-1]
run_dir = os.path.dirname(os.path.dirname(best))
os.makedirs("weights", exist_ok=True)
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
print("fine-tuning done in", round((time.time() - T0) / 3600, 2), "h")
'''

EVAL = '''from ultralytics import YOLO
import re
def val(weights, data, tag, single=False, imgsz=640):
    r = YOLO(weights).val(data=data, split="test", imgsz=imgsz, device=0, batch=16, single_cls=single,
                          plots=False, project="/tmp/val", name=tag, exist_ok=True)
    d = {"P": float(r.box.mp), "R": float(r.box.mr), "mAP50": float(r.box.map50), "mAP50_95": float(r.box.map),
         "imgsz": imgsz}
    if not single:
        d["per_class_mAP50"] = {r.names[int(c)]: float(a) for c, a in zip(r.box.ap_class_index, r.box.ap50)}
    return d

def track_recall(weights, imgsz, conf=0.25):
    # per-pothole recall on the test video: GT boxes in consecutive frames (sorted by frame number) are linked
    # into one pothole track when IoU >= 0.3; a track is found if ANY of its frames has a detection IoU >= 0.5.
    imgs = sorted(Path("/tmp/ft/pk_test/images").iterdir(), key=lambda p: int(re.search(r"frame_(\d+)", p.name).group(1)))
    m = YOLO(weights); tracks = []; prev = []; found_box = n_box = 0
    for p in imgs:
        im = cv2.imread(str(p)); h, w = im.shape[:2]
        lp = Path("/tmp/ft/pk_test/labels") / (p.stem + ".txt")
        gts = [b for _, b in boxes([l for l in (lp.read_text().splitlines() if lp.exists() else []) if l.strip()], w, h)]
        r = m.predict(str(p), imgsz=imgsz, conf=conf, device=0, verbose=False)[0]
        dets = r.boxes.xyxy.cpu().numpy().tolist()
        cur = []
        for g in gts:
            hit = any(iou(g, d) >= 0.5 for d in dets); n_box += 1; found_box += hit
            best = max(prev, key=lambda t: iou(g, t[0]), default=None)
            if best is not None and iou(g, best[0]) >= 0.3 and best[1] not in [c[1] for c in cur]:
                tid = best[1]
            else:
                tid = len(tracks); tracks.append({"len": 0, "found": False})
            tracks[tid]["len"] += 1; tracks[tid]["found"] |= hit; cur.append((g, tid))
        prev = cur
    long = [t for t in tracks if t["len"] >= 3]
    return {"box_recall": found_box / max(n_box, 1), "n_boxes": n_box, "n_tracks": len(tracks),
            "track_recall": sum(t["found"] for t in tracks) / max(len(tracks), 1),
            "n_tracks_len3": len(long), "track_recall_len3": sum(t["found"] for t in long) / max(len(long), 1),
            "conf": conf, "imgsz": imgsz}

import cv2
V3 = glob.glob("/kaggle/input/**/sys_ft/best.pt", recursive=True)[0]
V = {"rdd_test_original": val(f"{SYS}/best.pt", "/tmp/ft/rdd_test.yaml", "ro"),
     "pk_test_original": val(f"{SYS}/best.pt", "/tmp/ft/pk_test.yaml", "o"),
     "pk_test_v3_640": val(V3, "/tmp/ft/pk_test.yaml", "v3"),
     "rdd_test_v3_640": val(V3, "/tmp/ft/rdd_test.yaml", "rv3"),
     "pk_test_finetuned": val("weights/best.pt", "/tmp/ft/pk_test.yaml", "f", imgsz=IMGSZ),
     "pk_test_finetuned_any": val("weights/best.pt", "/tmp/ft/pk_test.yaml", "fa", True, imgsz=IMGSZ),
     "rdd_test_finetuned": val("weights/best.pt", "/tmp/ft/rdd_test.yaml", "r", imgsz=IMGSZ)}
V["track"] = {"original": track_recall(f"{SYS}/best.pt", 640), "v3_640": track_recall(V3, 640),
              "finetuned": track_recall("weights/best.pt", IMGSZ)}
json.dump(V, open(f"{OUT}/val.json", "w"), indent=1)
print(json.dumps(V, indent=1))
'''

SA = '''sh(f"sed -i 's/^  imgsz: 640/  imgsz: {IMGSZ}/' configs/default.yaml && grep -n imgsz configs/default.yaml")
sh("python scripts/fit_surprise.py --weights weights/best.pt --images /tmp/ft/surprise/images --n 2000 --device 0")
save_outputs()
sh("python scripts/tune.py --weights weights/best.pt --images /tmp/ft/val/images --n 1100 --device 0")
if IMGSZ != 640 and "detector:" not in open("configs/tuned.yaml").read():
    open("configs/tuned.yaml", "a").write(f"detector:\\n  imgsz: {IMGSZ}\\n")   # so the CLI uses the same size
save_outputs()
sh(f"python scripts/evaluate.py --weights weights/best.pt --images /tmp/ft/pk_test/images --config configs/tuned.yaml "
   f"--device 0 --out {OUT}/sa_pk_test")
sh(f"python scripts/evaluate.py --weights weights/best.pt --images {W}/yolo/images/test --config configs/tuned.yaml "
   f"--n 1500 --device 0 --out {OUT}/sa_rdd_test")
save_outputs()
sh(f"ls -la {OUT}")
print("total hours:", round((time.time() - T0) / 3600, 2))
'''


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--user", required=True)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--hours", type=float, default=2.0)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--start", choices=["orig", "v3"], default="orig",
                    help="orig = RDD2022 best.pt; v3 = first Pakistan fine-tune (sys_ft in sa-roadnet-demo)")
    ap.add_argument("--slug", default="sa-roadnet-finetune-pk")
    args = ap.parse_args()
    fmt = dict(mode="finetune", url=RDD_URL, api=RDD_API, **MODES["full"])
    known = (Path(__file__).resolve().parent / "rdd_known_test.txt").read_text()
    cells = [CELLS[0].format(**fmt), f"KNOWN = '''{known}'''\n" + RDD_COPY, BUILD,
             TRAIN.format(hours=args.hours, imgsz=args.imgsz, epochs=args.epochs, batch=args.batch,
                         start='f"{SYS}/best.pt"' if args.start == "orig" else
                         'glob.glob("/kaggle/input/**/sys_ft/best.pt", recursive=True)[0]'), EVAL, SA]
    kdir = args.out / "kernel"
    kdir.mkdir(parents=True, exist_ok=True)
    nb = {"nbformat": 4, "nbformat_minor": 5,
          "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}},
          "cells": [{"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": c}
                    for c in cells]}
    (kdir / "sa_roadnet_finetune.ipynb").write_text(json.dumps(nb, indent=1))
    (kdir / "kernel-metadata.json").write_text(json.dumps({
        "id": f"{args.user}/{args.slug}", "title": args.slug,
        "code_file": "sa_roadnet_finetune.ipynb", "language": "python", "kernel_type": "notebook",
        "is_private": True, "enable_gpu": True, "enable_internet": True,
        "dataset_sources": [f"{args.user}/sa-roadnet-code", f"{args.user}/sa-roadnet-pakistan",
                            "aliabdelmenam/rdd-2022", f"{args.user}/sa-roadnet-demo"],
        "kernel_sources": [], "competition_sources": []}, indent=1))
    print("staged fine-tune kernel ->", kdir)


if __name__ == "__main__":
    main()
