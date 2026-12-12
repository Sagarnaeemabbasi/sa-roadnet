"""CNN analyzers: Eigen-CAM and Grad-CAM heatmaps, and the on-road relevance ratio.

Eigen-CAM (gradient-free) projects the activation map onto its first principal
component. Grad-CAM weights the activation channels by the gradient of one
detection's class score. Both are implemented directly on the hooked YOLOv8
activations (same maths as the pytorch-grad-cam library) because YOLOv8's tuple
outputs do not fit that library's generic model wrapper.

The heatmap serves two purposes: an explanation for repair teams, and evidence
for self-assessment: if the relevance for a detection does not lie inside the
box and on the road, the detection is less trustworthy.
"""
from __future__ import annotations

import cv2
import numpy as np
import torch


def eigen_cam(activation: torch.Tensor) -> np.ndarray:
    """activation (C,h,w) -> heatmap (h,w) in [0,1]."""
    a = activation.float()
    c, h, w = a.shape
    raw = a.reshape(c, h * w).T                  # (hw, C)
    m = raw - raw.mean(dim=0, keepdim=True)
    _, _, vh = torch.linalg.svd(m, full_matrices=False)
    proj = m @ vh[0]
    # SVD sign is arbitrary: orient the component so it follows activation strength
    strength = raw.norm(dim=1)
    if torch.dot(proj - proj.mean(), strength - strength.mean()) < 0:
        proj = -proj
    cam = proj.reshape(h, w).clamp(min=0).numpy()
    return cam / (cam.max() + 1e-9)


def grad_cam(net: torch.nn.Module, layer_idx: int, input_tensor: torch.Tensor,
             box_in: np.ndarray, cls: int) -> np.ndarray:
    """Grad-CAM for one detection. ``box_in`` is xyxy in letterboxed-input pixels."""
    store = {}
    layer = net.model[layer_idx]
    h1 = layer.register_forward_hook(lambda m, i, o: store.__setitem__("act", o))
    try:
        p0 = next(net.parameters())
        x = input_tensor.detach().clone().to(device=p0.device, dtype=p0.dtype)
        with torch.inference_mode(False), torch.enable_grad():
            x = x.clone().requires_grad_(True)   # params are frozen by Ultralytics; grads flow from input
            out = net(x)
            act = store["act"]
            act.retain_grad()
            y = out[0] if isinstance(out, (tuple, list)) else out   # (1, 4+nc, A)
            xywh, scores = y[0, :4].T, y[0, 4:]
            pred = torch.stack([xywh[:, 0] - xywh[:, 2] / 2, xywh[:, 1] - xywh[:, 3] / 2,
                                xywh[:, 0] + xywh[:, 2] / 2, xywh[:, 1] + xywh[:, 3] / 2], 1)
            from .._geometry import torch_iou
            ious = torch_iou(torch.as_tensor(box_in, dtype=pred.dtype, device=pred.device)[None], pred.detach())[0]
            idx = int(torch.argmax(ious * scores[cls].detach()))
            scores[cls, idx].backward()
            g = act.grad[0]
            weights = g.mean(dim=(1, 2), keepdim=True)
            cam = torch.relu((weights * act[0]).sum(0)).detach().float().cpu().numpy()
    finally:
        h1.remove()
    return cam / (cam.max() + 1e-9)


def to_frame(cam: np.ndarray, input_hw: tuple[int, int], frame_hw: tuple[int, int]) -> np.ndarray:
    """Map a feature-map heatmap back to original frame pixels, undoing the letterbox."""
    H, W = input_hw
    h, w = frame_hw
    cam_in = cv2.resize(cam.astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR)
    r = min(H / h, W / w)
    nw, nh = round(w * r), round(h * r)
    px, py = (W - nw) // 2, (H - nh) // 2
    crop = cam_in[py:py + nh, px:px + nw]
    return cv2.resize(crop, (w, h), interpolation=cv2.INTER_LINEAR)


def frame_to_input_box(box: list[float], input_hw: tuple[int, int], frame_hw: tuple[int, int]) -> np.ndarray:
    H, W = input_hw
    h, w = frame_hw
    r = min(H / h, W / w)
    px, py = (W - round(w * r)) // 2, (H - round(h * r)) // 2
    b = np.asarray(box, dtype=np.float32) * r
    return b + np.array([px, py, px, py], dtype=np.float32)


def on_road_relevance(heat: np.ndarray, box: list[float], road_top_fraction: float) -> float:
    """Share of relevance in a 2x context window that falls inside the box AND on the road.

    The road region is approximated as the frame below ``road_top_fraction`` of its
    height (dashboard camera geometry: sky and buildings sit at the top).
    """
    h, w = heat.shape
    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1
    cx1, cy1 = int(max(0, x1 - bw / 2)), int(max(0, y1 - bh / 2))
    cx2, cy2 = int(min(w, x2 + bw / 2)), int(min(h, y2 + bh / 2))
    window = heat[cy1:cy2, cx1:cx2].sum()
    if window <= 1e-9:
        return 0.0
    road_y = int(h * road_top_fraction)
    iy1 = int(max(y1, road_y))
    inside = heat[iy1:int(y2), int(x1):int(x2)].sum() if iy1 < y2 else 0.0
    return float(inside / window)


def overlay(frame: np.ndarray, heat: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    colour = cv2.applyColorMap((np.clip(heat, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_JET)
    return cv2.addWeighted(frame, 1 - alpha, colour, alpha, 0)


def discretise(ratio: float | None, cfg: dict) -> dict:
    if ratio is None:
        return {}
    return {"Relevance": "OnTarget" if ratio >= cfg["analyzer"]["relevance_on_target"] else "OffTarget"}
