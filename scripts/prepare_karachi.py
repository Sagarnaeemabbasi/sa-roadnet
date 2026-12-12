"""Turn the Roboflow YOLOv8 export of the Karachi frames into a train/val/test set split BY VIDEO.

    python scripts/prepare_karachi.py --zip data/karachi/labelled_yolov8.zip --out data/karachi/yolo

- Accepts any Roboflow split layout (train/valid/test folders, or one folder); all splits are merged.
- Class ids are mapped by NAME to ours (D00, D10, D20, D40), whatever order Roboflow used.
- Frame names come from scripts/prepare_labelling.py: <video>_tSSSSS_S.jpg (Roboflow may append
  _jpg.rf.<hash>). Duplicates of the same frame (e.g. augmented copies) are dropped, one kept.
- --add-missing-as-null adds uploaded frames that are not in the export (unannotated) with no boxes.
- Videos (not frames) are assigned to test / val / train so that test gets about --test-share of the
  boxes and val about --val-share: consecutive frames of one video never leak across splits.
Writes <out>/images/{train,val,test}, <out>/labels/..., <out>/data.yaml and <out>/split.json.
"""
import argparse
import json
import re
import shutil
import tempfile
import zipfile
from collections import defaultdict
from pathlib import Path

import yaml

OURS = ["D00", "D10", "D20", "D40"]
FRAME = re.compile(r"^(?P<vid>.+)_t(?P<t>\d{5}_\d)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--test-share", type=float, default=0.25)
    ap.add_argument("--val-share", type=float, default=0.15)
    ap.add_argument("--test-videos", nargs="*", help="force these video ids into test")
    ap.add_argument("--rename", nargs="*", default=[], help="map stray export class names, e.g. b=D40")
    ap.add_argument("--add-missing-as-null", type=Path,
                    help="folder of the frames that were uploaded (data/karachi/labelling/images); frames missing "
                         "from the export (left unannotated in Roboflow = seen, no damage) are added with no boxes")
    args = ap.parse_args()

    tmp = Path(tempfile.mkdtemp(prefix="khi_"))
    with zipfile.ZipFile(args.zip) as z:
        for m in z.namelist():                       # refuse paths that escape the folder
            if m.startswith("/") or ".." in Path(m).parts:
                raise SystemExit(f"unsafe path in zip: {m}")
        z.extractall(tmp)

    ymls = list(tmp.rglob("data.yaml"))
    if not ymls:
        raise SystemExit("no data.yaml in the export: export in YOLOv8 format")
    names = yaml.safe_load(ymls[0].read_text())["names"]
    if isinstance(names, dict):
        names = [names[k] for k in sorted(names)]
    cmap = {}
    for i, n in enumerate(names):
        ren = {a.split("=")[0].strip().upper(): a.split("=")[1].strip().upper() for a in args.rename}
        key = ren.get(str(n).strip().upper(), str(n).strip().upper())
        if key not in OURS:
            raise SystemExit(f"unknown class name '{n}' in export (expected {OURS})")
        cmap[str(i)] = str(OURS.index(key))
    print("class map (export id -> ours):", {names[int(k)]: OURS[int(v)] for k, v in cmap.items()})

    frames = {}                                       # (video, t) -> (image, label lines)
    skipped = []
    for img in sorted(tmp.rglob("*")):
        if img.suffix.lower() not in (".jpg", ".jpeg", ".png") or img.parent.name != "images":
            continue
        m = FRAME.match(img.stem)
        if not m:
            skipped.append(img.name)
            continue
        key = (m["vid"], m["t"])
        if key in frames:
            continue
        lbl = img.parent.parent / "labels" / (img.stem + ".txt")
        lines = []
        if lbl.exists():
            for l in lbl.read_text().splitlines():
                p = l.split()
                if len(p) == 5:                       # box: cls x y w h
                    lines.append(" ".join([cmap[p[0]]] + p[1:]))
                elif len(p) >= 7 and len(p) % 2 == 1:  # polygon (pen tool): cls x1 y1 x2 y2 ... -> its box
                    xs, ys = list(map(float, p[1::2])), list(map(float, p[2::2]))
                    x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
                    lines.append(f"{cmap[p[0]]} {(x0 + x1) / 2:.6f} {(y0 + y1) / 2:.6f} {x1 - x0:.6f} {y1 - y0:.6f}")
        frames[key] = (img, lines)
    if args.add_missing_as_null:
        added = 0
        for img in sorted(args.add_missing_as_null.iterdir()):
            m = FRAME.match(img.stem)
            if m and (m["vid"], m["t"]) not in frames:
                frames[(m["vid"], m["t"])] = (img, [])
                added += 1
        print(f"added {added} frames missing from the export as null (no damage)")
    if skipped:
        print(f"skipped {len(skipped)} files with unexpected names, e.g. {skipped[:3]}")
    if not frames:
        raise SystemExit("no frames found")

    per_vid = defaultdict(lambda: [0, 0])             # video -> [frames, boxes]
    for (v, _), (_, lines) in frames.items():
        per_vid[v][0] += 1
        per_vid[v][1] += len(lines)
    total = sum(b for _, b in per_vid.values())
    target = {"test": args.test_share, "val": args.val_share, "train": 1 - args.test_share - args.val_share}
    got = {s: 0 for s in target}
    assign = {}
    for v in args.test_videos or []:
        assign[v] = "test"
        got["test"] += per_vid[v][1]
    # biggest videos first, each to the split furthest below its share of the boxes
    for v, (_, b) in sorted(per_vid.items(), key=lambda x: -x[1][1]):
        if v in assign:
            continue
        s = max(target, key=lambda k: target[k] * total - got[k])
        assign[v] = s
        got[s] += b

    if args.out.exists():
        shutil.rmtree(args.out)
    for s in target:
        (args.out / "images" / s).mkdir(parents=True)
        (args.out / "labels" / s).mkdir(parents=True)
    for (v, t), (img, lines) in frames.items():
        s = assign[v]
        stem = f"{v}_t{t}"
        shutil.copy(img, args.out / "images" / s / f"{stem}{img.suffix.lower()}")
        (args.out / "labels" / s / f"{stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
    (args.out / "data.yaml").write_text(
        f"path: {args.out.resolve().as_posix()}\ntrain: images/train\nval: images/val\ntest: images/test\n"
        "names: {0: D00, 1: D10, 2: D20, 3: D40}\n")

    cls = defaultdict(lambda: defaultdict(int))
    for (v, _), (_, lines) in frames.items():
        for l in lines:
            cls[assign[v]][OURS[int(l.split()[0])]] += 1
    summary = {s: {"videos": sorted(v for v in assign if assign[v] == s),
                   "frames": sum(per_vid[v][0] for v in assign if assign[v] == s),
                   "boxes": got[s], "per_class": dict(cls[s])} for s in target}
    summary["per_video"] = {v: {"frames": f, "boxes": b, "split": assign[v]} for v, (f, b) in per_vid.items()}
    (args.out / "split.json").write_text(json.dumps(summary, indent=1))
    for s in target:
        print(f"{s:5s}: {summary[s]['frames']:4d} frames, {summary[s]['boxes']:4d} boxes, "
              f"{len(summary[s]['videos'])} videos {summary[s]['per_class']}")
    if min(got.values()) == 0:
        print("WARNING: a split has no boxes; label more frames or use --test-videos")
    shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
