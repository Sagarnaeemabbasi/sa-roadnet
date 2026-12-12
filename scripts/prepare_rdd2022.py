"""Convert RDD2022 (Pascal VOC XML) to a YOLO dataset with train/val/test splits.

RDD2022 test folders have no labels, so we split the labelled *train* folders of
every country into train/val/test (stratified by country).

Usage:
    python scripts/prepare_rdd2022.py --src data/raw/RDD2022 --dst data/rdd2022_yolo
"""
from __future__ import annotations

import argparse
import random
import shutil
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path

CLASSES = ["D00", "D10", "D20", "D40"]
IMG_EXT = (".jpg", ".jpeg", ".png")


def country_of(xml_path: Path, src: Path) -> str:
    """Folder name just above ``train`` (robust to extra top-level folders in the zip)."""
    parts = xml_path.relative_to(src).parts
    return parts[parts.index("train") - 1] if "train" in parts and parts.index("train") > 0 else "unknown"


def find_image(xml_path: Path, filename: str | None) -> Path | None:
    # Layout: <country>/train/annotations/xmls/x.xml  ->  <country>/train/images/x.jpg
    split_dir = xml_path.parent.parent.parent
    stems = [Path(filename).stem] if filename else []
    stems.append(xml_path.stem)
    for stem in stems:
        for ext in IMG_EXT:
            cand = split_dir / "images" / f"{stem}{ext}"
            if cand.exists():
                return cand
    return None


def voc_to_yolo(xml_path: Path) -> tuple[str | None, list[str], Counter]:
    root = ET.parse(xml_path).getroot()
    size = root.find("size")
    w, h = float(size.findtext("width")), float(size.findtext("height"))
    lines, counts = [], Counter()
    for obj in root.iter("object"):
        name = (obj.findtext("name") or "").strip()
        if name not in CLASSES:
            continue
        bb = obj.find("bndbox")
        x1, y1 = float(bb.findtext("xmin")), float(bb.findtext("ymin"))
        x2, y2 = float(bb.findtext("xmax")), float(bb.findtext("ymax"))
        x1, x2 = max(0, min(x1, x2)), min(w, max(x1, x2))
        y1, y2 = max(0, min(y1, y2)), min(h, max(y1, y2))
        if x2 - x1 < 2 or y2 - y1 < 2:
            continue
        cx, cy = (x1 + x2) / 2 / w, (y1 + y2) / 2 / h
        lines.append(f"{CLASSES.index(name)} {cx:.6f} {cy:.6f} {(x2-x1)/w:.6f} {(y2-y1)/h:.6f}")
        counts[name] += 1
    return root.findtext("filename"), lines, counts


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, type=Path, help="extracted RDD2022 root")
    ap.add_argument("--dst", required=True, type=Path)
    ap.add_argument("--val", type=float, default=0.1)
    ap.add_argument("--test", type=float, default=0.1)
    ap.add_argument("--keep-empty", type=float, default=0.3,
                    help="fraction of images without target classes to keep as negatives")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--symlink", action="store_true",
                    help="symlink images instead of copying (saves disk on Kaggle)")
    args = ap.parse_args()
    rng = random.Random(args.seed)

    by_country: dict[str, list[tuple[Path, list[str]]]] = defaultdict(list)
    totals, missing = Counter(), 0
    for xml_path in sorted(args.src.rglob("*.xml")):
        if "train" not in xml_path.parts:
            continue
        filename, lines, counts = voc_to_yolo(xml_path)
        if not lines and rng.random() > args.keep_empty:
            continue
        img = find_image(xml_path, filename)
        if img is None:
            missing += 1
            continue
        by_country[country_of(xml_path, args.src)].append((img, lines))
        totals.update(counts)

    split_counts = Counter()
    for country, items in by_country.items():
        rng.shuffle(items)
        n_val, n_test = int(len(items) * args.val), int(len(items) * args.test)
        splits = {"test": items[:n_test], "val": items[n_test:n_test + n_val],
                  "train": items[n_test + n_val:]}
        for split, rows in splits.items():
            (args.dst / "images" / split).mkdir(parents=True, exist_ok=True)
            (args.dst / "labels" / split).mkdir(parents=True, exist_ok=True)
            for img, lines in rows:
                name = img.stem if img.stem.startswith(country) else f"{country}_{img.stem}"
                target = args.dst / "images" / split / f"{name}{img.suffix.lower()}"
                if args.symlink:
                    target.unlink(missing_ok=True)
                    target.symlink_to(img.resolve())
                else:
                    shutil.copy2(img, target)
                (args.dst / "labels" / split / f"{name}.txt").write_text("\n".join(lines))
            split_counts[split] += len(rows)

    yaml_text = (f"path: {args.dst.resolve().as_posix()}\ntrain: images/train\n"
                 f"val: images/val\ntest: images/test\nnames:\n"
                 + "".join(f"  {i}: {c}\n" for i, c in enumerate(CLASSES)))
    (args.dst / "rdd2022.yaml").write_text(yaml_text)
    print("countries:", {k: len(v) for k, v in by_country.items()})
    print("splits:", dict(split_counts), "| instances:", dict(totals), "| images not found:", missing)
    print("dataset yaml:", args.dst / "rdd2022.yaml")


if __name__ == "__main__":
    main()
