"""Privacy filter (proposal Sec. 12): blur faces and licence plates before any frame is stored.

A COCO-pretrained YOLOv8n finds people and vehicles; geometric rules select the
regions to blur:
  * person      -> top ``head_fraction`` of the box (head / face)
  * car/bus/truck -> lower-centre band of the box (where plates are mounted)
  * motorcycle  -> lower half of the box (rear plate); riders are covered as persons
``mode: full`` blurs every person and vehicle box completely instead.
Detection of road damage always runs on the raw frame; only stored copies are blurred.
"""
from __future__ import annotations

import cv2
import numpy as np

PERSON, CAR, MOTORCYCLE, BUS, TRUCK = 0, 2, 3, 5, 7


class PrivacyFilter:
    def __init__(self, cfg: dict):
        from ultralytics import YOLO

        p = cfg["privacy"]
        self.cfg = p
        self.device = cfg["detector"]["device"]
        self.model = YOLO(p["model"])

    def regions(self, frame: np.ndarray) -> list[tuple[int, int, int, int]]:
        res = self.model.predict(frame, imgsz=self.cfg.get("imgsz", 640), conf=self.cfg["conf"],
                                 classes=[PERSON, CAR, MOTORCYCLE, BUS, TRUCK],
                                 device=self.device, verbose=False)[0]
        h, w = frame.shape[:2]
        out = []
        for (x1, y1, x2, y2), c in zip(res.boxes.xyxy.cpu().numpy(), res.boxes.cls.cpu().numpy().astype(int)):
            bw, bh = x2 - x1, y2 - y1
            if self.cfg["mode"] == "full":
                r = (x1, y1, x2, y2)
            elif c == PERSON:
                r = (x1, y1, x2, y1 + bh * self.cfg["head_fraction"])
            elif c == MOTORCYCLE:
                r = (x1, y1 + bh * 0.5, x2, y2)
            else:                                           # car, bus, truck
                r = (x1 + bw * 0.15, y1 + bh * 0.55, x2 - bw * 0.15, y2)
            pad = 4
            out.append((int(max(0, r[0] - pad)), int(max(0, r[1] - pad)),
                        int(min(w, r[2] + pad)), int(min(h, r[3] + pad))))
        return out

    def apply(self, frame: np.ndarray) -> tuple[np.ndarray, int]:
        out = frame.copy()
        regs = self.regions(frame)
        for x1, y1, x2, y2 in regs:
            roi = out[y1:y2, x1:x2]
            if roi.size == 0:
                continue
            # pixelate then blur: irreversible and visually clear
            small = cv2.resize(roi, (max(1, roi.shape[1] // 12), max(1, roi.shape[0] // 12)),
                               interpolation=cv2.INTER_LINEAR)
            out[y1:y2, x1:x2] = cv2.GaussianBlur(
                cv2.resize(small, (roi.shape[1], roi.shape[0]), interpolation=cv2.INTER_NEAREST), (0, 0), 3)
        return out, len(regs)
