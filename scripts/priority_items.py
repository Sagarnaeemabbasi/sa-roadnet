"""Pick detections for the repair-priority agreement study (Cohen's kappa, proposal 7.4).

    python scripts/priority_items.py --weights best.pt --images <yolo>/images/test --per-class 15 --out out/priority

Takes real damage only (detections that match a ground-truth box of the same class, IoU >= 0.5,
confidence >= --min-conf), at most one per image, --per-class per damage class, in a fixed random
order. For each it stores the image with the box drawn and the system's repair priority from the
priority BN. A still image has no persistence (Low) and no known road class (left unobserved),
so raters are told to judge the damage itself on an average city road.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sa_roadnet.bayes.priority import PriorityBN  # noqa: E402
from sa_roadnet.config import load_config  # noqa: E402
from sa_roadnet.evaluation import list_images, load_gt  # noqa: E402
from sa_roadnet.perception.detector import box_iou  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--images", required=True)
    ap.add_argument("--per-class", type=int, default=15)
    ap.add_argument("--min-conf", type=float, default=0.3)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from ultralytics import YOLO
    cfg = load_config()
    pbn = PriorityBN(cfg)
    yolo = YOLO(args.weights)
    names = yolo.names
    out = Path(args.out)
    (out / "items").mkdir(parents=True, exist_ok=True)

    imgs = list_images(Path(args.images))
    order = np.random.default_rng(args.seed).permutation(len(imgs))
    need = {c: args.per_class for c in ["D00", "D10", "D20", "D40"]}
    picked = []
    for k in order:
        if not any(need.values()):
            break
        p = imgs[k]
        img = cv2.imread(str(p))
        if img is None:
            continue
        h, w = img.shape[:2]
        r = yolo.predict(img, imgsz=640, conf=args.min_conf, device=args.device, verbose=False)[0]
        if not len(r.boxes):
            continue
        gt_b, gt_c = load_gt(p, (h, w))
        boxes = r.boxes.xyxy.cpu().numpy()
        confs = r.boxes.conf.cpu().numpy()
        clss = r.boxes.cls.cpu().numpy().astype(int)
        cands = []
        for i in np.argsort(-confs):
            cls = names[clss[i]]
            if need.get(cls, 0) <= 0 or not len(gt_b):
                continue
            ious = box_iou(boxes[i:i + 1], gt_b)[0]
            if ((ious >= 0.5) & (gt_c == clss[i])).any():
                cands.append(i)
        if not cands:
            continue
        i = cands[0]
        cls = names[clss[i]]
        x1, y1, x2, y2 = boxes[i]
        area = float((x2 - x1) * (y2 - y1) / (w * h))
        pri = pbn.assess(pbn.evidence(cls, area, frames_seen=1, road_class=None))
        n = len(picked) + 1
        vis = img.copy()
        cv2.rectangle(vis, (int(x1), int(y1)), (int(x2), int(y2)), (0, 230, 255), 3)
        fn = f"items/item_{n:03d}.jpg"
        cv2.imwrite(str(out / fn), vis, [cv2.IMWRITE_JPEG_QUALITY, 88])
        picked.append({"item": n, "image": fn, "source": p.name, "cls": cls, "conf": round(float(confs[i]), 3),
                       "box_area_frac": round(area, 4), "size": pbn.evidence(cls, area, 1, None)["Size"],
                       "system_severity": pri["severity"], "system_priority": pri["priority"],
                       "priority_probs": {k2: round(v, 3) for k2, v in pri["priority_probs"].items()}})
        need[cls] -= 1
        print(n, cls, pri["priority"], flush=True)

    # shuffle presentation order so classes are mixed, then renumber
    rng = np.random.default_rng(args.seed + 1)
    perm = rng.permutation(len(picked))
    final = []
    for new_n, j in enumerate(perm, 1):
        it = dict(picked[j])
        old = out / it["image"]
        it["item"], it["image"] = new_n, f"items/p{new_n:03d}.jpg"
        old.rename(out / it["image"])
        final.append(it)
    (out / "priority_items.json").write_text(json.dumps(final, indent=1))
    print("picked", len(final), {c: sum(1 for x in final if x["cls"] == c) for c in need},
          "system priorities", {p: sum(1 for x in final if x["system_priority"] == p) for p in ["Low", "Medium", "High"]})


if __name__ == "__main__":
    main()
