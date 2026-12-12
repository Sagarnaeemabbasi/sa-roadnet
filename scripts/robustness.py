"""Domain-shift robustness: run perception on clean and corrupted copies of labelled images.

Corruptions model Karachi conditions: night (dark + sensor noise), motion blur, noise,
heavy JPEG compression, haze (low contrast). Boxes are unchanged, so labels are reused.
For every (corruption, split) it saves the raw signals of every detection (including
per-detection Grad-CAM relevance) and the per-image surprise scores; fitting and
evaluation then run offline (scripts/robustness_eval.py).

    python scripts/robustness.py --weights weights/best.pt --root data/rdd2022_yolo --n-val 500 --n-test 600 \
        --work /tmp/robust --out outputs/robust --device 0
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2  # noqa: E402
import numpy as np  # noqa: E402


def night(img, rng):
    out = img.astype(np.float32) * 0.28
    out += rng.normal(0, 6, img.shape)
    return np.clip(out, 0, 255).astype(np.uint8)


def motion_blur(img, rng, k=21):
    kernel = np.zeros((k, k), np.float32)
    kernel[k // 2, :] = 1.0 / k
    return cv2.filter2D(img, -1, kernel)


def noise(img, rng):
    return np.clip(img.astype(np.float32) + rng.normal(0, 30, img.shape), 0, 255).astype(np.uint8)


def jpeg(img, rng, q=10):
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


def haze(img, rng):
    return cv2.addWeighted(img, 0.45, np.full_like(img, 220), 0.55, 0)


CORRUPTIONS = {"clean": None, "night": night, "motion_blur": motion_blur, "noise": noise,
               "jpeg": jpeg, "haze": haze}


def build_set(images: list[Path], root: Path, split: str, name: str, work: Path, seed: int) -> Path:
    """Write corrupted copies under work/<name>/images/<split> with labels/<split> copied."""
    img_dir = work / name / "images" / split
    lbl_dir = work / name / "labels" / split
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    fn = CORRUPTIONS[name]
    for p in images:
        img = cv2.imread(str(p))
        if img is None:
            continue
        cv2.imwrite(str(img_dir / p.name), img if fn is None else fn(img, rng), [cv2.IMWRITE_JPEG_QUALITY, 95])
        lbl = root / "labels" / split / f"{p.stem}.txt"
        if lbl.exists():
            shutil.copy(lbl, lbl_dir / lbl.name)
    return img_dir


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--stats", help="feature_stats.npz (default from config)")
    ap.add_argument("--root", required=True, type=Path, help="YOLO dataset root (images/, labels/)")
    ap.add_argument("--n-val", type=int, default=500)
    ap.add_argument("--n-test", type=int, default=600)
    ap.add_argument("--corruptions", nargs="*", default=list(CORRUPTIONS))
    ap.add_argument("--work", type=Path, default=Path("/tmp/robust"))
    ap.add_argument("--out", type=Path, default=Path("outputs/robust"))
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    from sa_roadnet.config import DEFAULT_CONFIG, load_config
    from sa_roadnet.evaluation import collect, list_images
    from sa_roadnet.pipeline import SARoadNet

    over = {"detector": {"weights": args.weights, "device": args.device},
            "analyzer": {"also_gradcam": True}, "privacy": {"enabled": False}}
    if args.stats:
        over["surprise"] = {"stats_path": args.stats}
    system = SARoadNet(load_config(DEFAULT_CONFIG, over))
    args.out.mkdir(parents=True, exist_ok=True)
    for split, n in (("val", args.n_val), ("test", args.n_test)):
        images = list_images(args.root / "images" / split, n, seed=1)
        for i, name in enumerate(args.corruptions):
            img_dir = build_set(images, args.root, split, name, args.work, seed=100 + i)
            rows, surprises = collect(system, list_images(img_dir), f"{name}/{split}")
            for r in rows:
                r["corruption"] = name
            (args.out / f"rows_{name}_{split}.json").write_text(
                json.dumps({"rows": rows, "surprises": surprises}, default=float))
            print(f"{name}/{split}: {len(rows)} detections, "
                  f"{np.mean([r['correct'] for r in rows]) if rows else float('nan'):.3f} correct", flush=True)
            shutil.rmtree(args.work / name, ignore_errors=True)


if __name__ == "__main__":
    main()
