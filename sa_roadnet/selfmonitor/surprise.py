"""Surprise (Friston): how unexpected a frame is under the model of the training data.

We fit a Gaussian (mean + Ledoit-Wolf shrunk covariance) to pooled backbone
features of RDD2022 training images. The squared Mahalanobis distance of a new
frame's features is (up to constants) its negative log-likelihood, a practical
proxy for surprise / variational free energy.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np


class SurpriseModel:
    def __init__(self, mean: np.ndarray, precision: np.ndarray, threshold: float,
                 train_scores: np.ndarray | None = None):
        self.mean, self.precision, self.threshold = mean, precision, float(threshold)
        self.train_scores = train_scores

    @classmethod
    def fit(cls, features: np.ndarray, quantile: float = 0.95) -> "SurpriseModel":
        from sklearn.covariance import LedoitWolf

        lw = LedoitWolf().fit(features)
        m = cls(lw.location_, lw.precision_, 0.0)
        scores = np.array([m.score(f) for f in features])
        m.threshold, m.train_scores = float(np.quantile(scores, quantile)), scores
        return m

    def score(self, feature: np.ndarray) -> float:
        d = feature - self.mean
        return float(np.sqrt(max(d @ self.precision @ d, 0.0)))

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, mean=self.mean, precision=self.precision, threshold=self.threshold,
                 train_scores=self.train_scores if self.train_scores is not None else np.array([]))

    @classmethod
    def load(cls, path: str | Path) -> "SurpriseModel | None":
        if not Path(path).exists():
            return None
        z = np.load(path)
        return cls(z["mean"], z["precision"], float(z["threshold"]), z["train_scores"])


def discretise(surprise: float | None, entropy: float, model: SurpriseModel | None, cfg: dict) -> dict:
    ev = {"Entropy": "High" if entropy > cfg["surprise"]["entropy_high"] else "Low"}
    if surprise is not None and model is not None:
        ev["Surprise"] = "High" if surprise > model.threshold else "Low"
    return ev
