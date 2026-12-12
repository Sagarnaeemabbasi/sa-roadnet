"""Proto-self (Damasio): moment-to-moment map of the system's operating state.

The "body" of a camera-based perceptor is its sensor input, so the proto-self
tracks lighting, sharpness and camera motion of every analysed frame, plus the
inference time recorded by the detector.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class ProtoSelfState:
    brightness: float      # mean grey level 0..255
    blur: float            # variance of Laplacian (higher = sharper)
    motion: float | None   # mean optical-flow magnitude vs previous native frame (px @ 320w)


def _grey(frame: np.ndarray, width: int) -> np.ndarray:
    g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
    h = int(g.shape[0] * width / g.shape[1])
    return cv2.resize(g, (width, h), interpolation=cv2.INTER_AREA)


def measure(frame: np.ndarray, prev_frame: np.ndarray | None = None) -> ProtoSelfState:
    g640 = _grey(frame, 640)
    brightness = float(g640.mean())
    blur = float(cv2.Laplacian(g640, cv2.CV_64F).var())
    motion = None
    if prev_frame is not None:
        a, b = _grey(prev_frame, 320), _grey(frame, 320)
        flow = cv2.calcOpticalFlowFarneback(a, b, None, 0.5, 3, 15, 3, 5, 1.2, 0)
        motion = float(np.linalg.norm(flow, axis=2).mean())
    return ProtoSelfState(brightness, blur, motion)


def discretise(state: ProtoSelfState, cfg: dict) -> dict:
    c = cfg["proto_self"]
    ev = {
        "Lighting": "Good" if c["brightness_low"] <= state.brightness <= c["brightness_high"] else "Poor",
        "Blur": "Sharp" if state.blur >= c["blur_threshold"] else "Blurry",
    }
    if state.motion is not None:
        ev["Motion"] = "High" if state.motion > c["motion_threshold"] else "Low"
    return ev
