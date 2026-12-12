"""Fit the feature-space surprise model (mean + covariance of backbone features).

    python scripts/fit_surprise.py --weights weights/best.pt --images data/rdd2022_yolo/images/train --n 2000
"""
import argparse
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from tqdm import tqdm  # noqa: E402

from sa_roadnet.config import load_config  # noqa: E402
from sa_roadnet.perception.detector import Detector  # noqa: E402
from sa_roadnet.selfmonitor.surprise import SurpriseModel  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--images", required=True, type=Path)
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    cfg = load_config(overrides={"detector": {"weights": args.weights, "device": args.device}})
    det = Detector(cfg)
    imgs = sorted(p for p in args.images.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    random.Random(0).shuffle(imgs)
    feats = [det.features_only(cv2.imread(str(p))) for p in tqdm(imgs[: args.n])]
    model = SurpriseModel.fit(np.stack(feats), cfg["surprise"]["mahalanobis_quantile"])
    out = args.out or cfg["surprise"]["stats_path"]
    model.save(out)
    print(f"saved {out}; dim={len(model.mean)} threshold={model.threshold:.2f}")


if __name__ == "__main__":
    main()
