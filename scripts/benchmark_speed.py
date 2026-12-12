"""Inference speed (frames per second) of each stage, as asked in the proposal's evaluation plan.

    python scripts/benchmark_speed.py --images outputs/<run>/frames --weights weights/best.pt --repeat 3

Measures, per frame (after warm-up):
  1. plain YOLOv8: one deterministic forward pass (the detector-only baseline)
  2. SA detector: base pass + MC-dropout passes + TTA (only when there are detections)
  3. full per-frame analysis: 2 + proto-self, surprise, Eigen-CAM, BN evidence
     (optionally + per-detection Grad-CAM with --gradcam)
Writes a JSON next to --out.
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def timed(fn, frames, repeat):
    fn(frames[0])                                   # warm-up
    ts = []
    for _ in range(repeat):
        for f in frames:
            t0 = time.perf_counter()
            fn(f)
            ts.append(time.perf_counter() - t0)
    ts = np.array(ts)
    return {"ms_per_frame": round(float(ts.mean() * 1000), 1), "fps": round(float(1 / ts.mean()), 2),
            "ms_p90": round(float(np.percentile(ts, 90) * 1000), 1), "n": int(len(ts))}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True)
    ap.add_argument("--weights", default="weights/best.pt")
    ap.add_argument("--stats", default=None, help="feature_stats.npz of the same model (default: config)")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--gradcam", action="store_true")
    ap.add_argument("--out", default="results/speed/speed.json")
    args = ap.parse_args()

    import torch
    from sa_roadnet.config import load_config
    from sa_roadnet.pipeline import SARoadNet

    ov = {"detector": {"weights": args.weights, "device": args.device}, "analyzer": {"also_gradcam": args.gradcam}}
    if args.stats:
        ov["surprise"] = {"stats_path": args.stats}
    cfg = load_config(overrides=ov)
    frames = [cv2.imread(str(p)) for p in sorted(Path(args.images).glob("*.jpg"))]
    frames = [f for f in frames if f is not None]
    sa = SARoadNet(cfg)
    det = sa.detector

    res = {"device": args.device, "cpu": platform.processor(), "threads": torch.get_num_threads(),
           "frame_hw": list(frames[0].shape[:2]), "imgsz": cfg["detector"]["imgsz"],
           "mc_passes": cfg["detector"]["mc_passes"], "tta": cfg["detector"]["tta"],
           "frames": len(frames), "weights": args.weights}
    res["plain_yolo"] = timed(lambda f: det._predict(f), frames, args.repeat)
    res["sa_detector_mc_tta"] = timed(lambda f: det.detect(f, mc=True), frames, args.repeat)
    res["full_frame_analysis"] = timed(lambda f: sa.analyse_frame(f), frames, args.repeat)
    res["mean_detections_per_frame"] = round(float(np.mean([len(det.detect(f).detections) for f in frames])), 2)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
