"""Extract the pothole images of the Pakistan Road Anomaly Dataset as a YOLO test set.

    python scripts/prepare_pakistan.py --zip data/pakistan/Road_Anomaly_Dataset.zip --out data/pakistan/yolo

Source: Road Anomaly Dataset (Zenodo record 13832363, CC BY 4.0), images from sites in Pakistan,
YOLO boxes for five classes; class 2 is "pothole" (checked visually). Only images that contain a
pothole box are kept (all of its train/valid/test splits: SA-RoadNet never trained on them), and only
the pothole boxes are kept, remapped to our class 3 (D40). Cracks are not labelled in this dataset.
"""
from __future__ import annotations

import argparse
import zipfile
from pathlib import Path

SRC_POTHOLE, DST_D40 = "2", "3"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out)
    (out / "images" / "test").mkdir(parents=True, exist_ok=True)
    (out / "labels" / "test").mkdir(parents=True, exist_ok=True)
    z = zipfile.ZipFile(args.zip)
    n_img = n_box = 0
    for name in z.namelist():
        if "/labels/" not in name or not name.endswith(".txt"):
            continue
        lines = [l.split() for l in z.read(name).decode(errors="ignore").splitlines() if l.strip()]
        keep = [" ".join([DST_D40] + l[1:5]) for l in lines if l[0] == SRC_POTHOLE and len(l) >= 5]
        if not keep:
            continue
        img = name.replace("/labels/", "/images/")[:-4] + ".jpg"
        if img not in z.NameToInfo:
            continue
        split = name.split("/")[-3]                       # keep source split in the file name
        stem = f"{split}_{Path(name).stem}"
        (out / "images" / "test" / f"{stem}.jpg").write_bytes(z.read(img))
        (out / "labels" / "test" / f"{stem}.txt").write_text("\n".join(keep) + "\n")
        n_img += 1
        n_box += len(keep)
    (out / "pakistan.yaml").write_text(
        f"path: {out.resolve().as_posix()}\ntrain: images/test\nval: images/test\ntest: images/test\n"
        "names: {0: D00, 1: D10, 2: D20, 3: D40}\n")
    print(f"{n_img} images, {n_box} pothole boxes -> {out}")


if __name__ == "__main__":
    main()
