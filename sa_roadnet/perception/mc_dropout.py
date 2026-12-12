"""Monte Carlo dropout for the YOLOv8 detection head.

YOLOv8 has no dropout, so we insert a Dropout2d before the final 1x1 conv of
each classification branch (``Detect.cv3[i]``) and, optionally, each box branch
(``Detect.cv2[i]``). Called once before fine-tuning (so the head learns with
dropout) and again at inference (a no-op if the weights already contain it).
"""
from __future__ import annotations

import torch.nn as nn


def _detect_head(model: nn.Module) -> nn.Module:
    for m in model.modules():
        if m.__class__.__name__ in ("Detect", "v10Detect") and hasattr(m, "cv3"):
            return m
    raise ValueError("No YOLO Detect head found in model")


def _wrap(branch: nn.Sequential, p: float) -> nn.Sequential:
    layers = list(branch.children())
    if any(isinstance(layer, nn.Dropout2d) for layer in layers):
        return branch
    return nn.Sequential(*layers[:-1], nn.Dropout2d(p), layers[-1])


def add_mc_dropout(model: nn.Module, p: float = 0.1, box_branch: bool = False) -> int:
    """Insert dropout into the detect head in place. Returns number of dropout layers."""
    head = _detect_head(model)
    branches = [head.cv3] + ([head.cv2] if box_branch else [])
    for ml in branches:
        for i in range(len(ml)):
            ml[i] = _wrap(ml[i], p)
    return len(mc_dropout_layers(model))


def mc_dropout_layers(model: nn.Module) -> list[nn.Module]:
    return [m for m in model.modules() if isinstance(m, (nn.Dropout, nn.Dropout2d))]


def set_mc_mode(model: nn.Module, active: bool) -> None:
    """Switch only the dropout layers between train (sampling) and eval mode."""
    for m in mc_dropout_layers(model):
        m.train(active)
