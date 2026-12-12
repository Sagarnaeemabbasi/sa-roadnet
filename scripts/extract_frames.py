"""Extract frames from Karachi road videos for annotation (e.g. in CVAT).

Usage:
    python scripts/extract_frames.py --videos data/karachi/videos --out data/karachi/frames --fps 1
"""
import argparse
from pathlib import Path

import sys

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--fps", type=float, default=1.0)
    ap.add_argument("--no-blur", action="store_true", help="skip face/plate blurring (not recommended)")
    args = ap.parse_args()
    privacy = None
    if not args.no_blur:
        from sa_roadnet.config import load_config
        from sa_roadnet.privacy import PrivacyFilter
        privacy = PrivacyFilter(load_config())
    args.out.mkdir(parents=True, exist_ok=True)
    vids = [p for p in sorted(args.videos.iterdir()) if p.suffix.lower() in (".mp4", ".mov", ".avi", ".mkv")]
    for vid in vids:
        cap = cv2.VideoCapture(str(vid))
        native = cap.get(cv2.CAP_PROP_FPS) or 30.0
        step = max(1, round(native / args.fps))
        i = saved = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if i % step == 0:
                if privacy:
                    frame, _ = privacy.apply(frame)
                cv2.imwrite(str(args.out / f"{vid.stem}_{i:06d}.jpg"), frame)
                saved += 1
            i += 1
        cap.release()
        print(f"{vid.name}: {saved} frames")


if __name__ == "__main__":
    main()
