"""Perceptor (Haykin): YOLOv8 detector with predictive-uncertainty estimation.

One frame is analysed with:
  * a deterministic base pass (dropout off) -> the candidate detections,
  * ``mc_passes`` Monte Carlo dropout passes and an optional TTA pass.
Each base detection is matched (IoU) to the boxes of every extra pass. From the
class votes (plus a "missed" bin) we compute the predictive entropy, i.e. the
perceptor's entropic state, and the mean/std of confidence.

During the base pass, forward hooks capture:
  * the pooled backbone feature vector (for Mahalanobis surprise),
  * the activation map used by the CNN analyzers (Eigen-CAM / Grad-CAM),
  * the letterboxed input tensor (needed to map heatmaps back and for Grad-CAM).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch

from .mc_dropout import add_mc_dropout, set_mc_mode


def box_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU between (N,4) and (M,4) xyxy boxes."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-9)


@dataclass
class Detection:
    box: list[float]            # xyxy in original frame pixels
    cls: int
    cls_name: str
    conf: float                 # base-pass confidence
    conf_mean: float = 0.0      # mean over all passes (0 when missed)
    conf_std: float = 0.0
    entropy: float = 0.0        # predictive entropy over {classes, missed} (nats)
    hit_rate: float = 1.0       # share of extra passes that found the box
    class_probs: dict = field(default_factory=dict)


@dataclass
class FrameResult:
    detections: list[Detection]
    feature: np.ndarray | None          # pooled backbone features
    cam_activation: torch.Tensor | None  # (C,h,w) activation for analyzers
    input_tensor: torch.Tensor | None    # (1,3,H,W) letterboxed input
    infer_ms: float = 0.0


class Detector:
    def __init__(self, cfg: dict):
        from ultralytics import YOLO

        d = cfg["detector"]
        self.cfg = d
        self.feature_layer = cfg["surprise"]["feature_layer"]
        self.cam_layer = cfg["analyzer"]["layer"]
        self.yolo = YOLO(d["weights"])
        self.names = self.yolo.names
        self.net = None
        self._capture = False
        self._store: dict = {}

    # ------------------------------------------------------------------ setup
    def _predict(self, frame, augment=False):
        return self.yolo.predict(frame, imgsz=self.cfg["imgsz"], conf=self.cfg["conf"],
                                 iou=self.cfg["iou"], device=self.cfg["device"],
                                 max_det=self.cfg.get("max_det", 30), augment=augment, verbose=False)[0]

    def _setup(self, frame) -> None:
        self._predict(frame)                       # builds the predictor (fuses, eval)
        self.net = self.yolo.predictor.model.model  # underlying DetectionModel
        n = add_mc_dropout(self.net, p=0.1)
        layers = self.net.model

        def keep(name):
            def hook(_m, _inp, out):
                if self._capture:
                    self._store[name] = out
            return hook

        def keep_input(_m, inp):
            if self._capture:
                self._store["input"] = inp[0]

        layers[0].register_forward_pre_hook(keep_input)
        layers[self.feature_layer].register_forward_hook(keep("feature"))
        layers[self.cam_layer].register_forward_hook(keep("cam"))
        self.n_dropout = n

    # -------------------------------------------------------------- inference
    @staticmethod
    def _boxes(res) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        b = res.boxes
        return (b.xyxy.cpu().numpy(), b.conf.cpu().numpy(), b.cls.cpu().numpy().astype(int))

    def detect(self, frame: np.ndarray, mc: bool = True) -> FrameResult:
        """``mc=False`` skips the MC-dropout / TTA passes (single deterministic look)."""
        import time

        if self.net is None:
            self._setup(frame)
        t0 = time.perf_counter()

        set_mc_mode(self.net, False)
        self._capture, self._store = True, {}
        base = self._predict(frame)
        self._capture = False
        boxes, confs, clss = self._boxes(base)

        passes = []
        if len(boxes) and mc:
            set_mc_mode(self.net, True)
            for _ in range(self.cfg["mc_passes"]):
                passes.append(self._boxes(self._predict(frame)))
            set_mc_mode(self.net, False)
            if self.cfg.get("tta"):
                passes.append(self._boxes(self._predict(frame, augment=True)))

        nc = len(self.names)
        dets = []
        for i in range(len(boxes)):
            votes = np.zeros(nc + 1)            # last bin = "missed"
            votes[clss[i]] += 1
            cs = [confs[i]]
            for pb, pc, pk in passes:
                ious = box_iou(boxes[i:i + 1], pb)[0] if len(pb) else np.array([])
                if len(ious) and ious.max() >= self.cfg["match_iou"]:
                    j = int(ious.argmax())
                    votes[pk[j]] += 1
                    cs.append(pc[j])
                else:
                    votes[nc] += 1
                    cs.append(0.0)
            p = votes / votes.sum()
            ent = max(0.0, float(-(p[p > 0] * np.log(p[p > 0])).sum()))
            dets.append(Detection(
                box=boxes[i].tolist(), cls=int(clss[i]), cls_name=self.names[int(clss[i])],
                conf=float(confs[i]), conf_mean=float(np.mean(cs)), conf_std=float(np.std(cs)),
                entropy=ent, hit_rate=float(1 - votes[nc] / max(1, len(passes))),
                class_probs={self.names[k]: round(float(p[k]), 3) for k in range(nc) if p[k] > 0}
                | ({"missed": round(float(p[nc]), 3)} if p[nc] > 0 else {}),
            ))

        feat = self._store.get("feature")
        feature = feat.float().mean(dim=(2, 3))[0].cpu().numpy() if feat is not None else None
        cam = self._store.get("cam")
        return FrameResult(
            detections=dets, feature=feature,
            cam_activation=cam[0].detach().float().cpu() if cam is not None else None,
            input_tensor=self._store.get("input"),
            infer_ms=(time.perf_counter() - t0) * 1000,
        )

    def features_only(self, frame: np.ndarray) -> np.ndarray:
        """Pooled backbone features for one image (used to fit surprise statistics)."""
        if self.net is None:
            self._setup(frame)
        set_mc_mode(self.net, False)
        self._capture, self._store = True, {}
        self._predict(frame)
        self._capture = False
        return self._store["feature"].float().mean(dim=(2, 3))[0].cpu().numpy()
