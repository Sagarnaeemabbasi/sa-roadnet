"""Evaluation metrics for the self-awareness layer (proposal Sec. 7.4)."""
from __future__ import annotations

import numpy as np


def expected_calibration_error(conf, correct, n_bins: int = 10) -> tuple[float, list[dict]]:
    conf, correct = np.asarray(conf, float), np.asarray(correct, float)
    edges = np.linspace(0, 1, n_bins + 1)
    ece, bins = 0.0, []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi) if lo > 0 else (conf >= lo) & (conf <= hi)
        if m.any():
            gap = abs(conf[m].mean() - correct[m].mean())
            ece += m.mean() * gap
            bins.append({"lo": lo, "hi": hi, "n": int(m.sum()),
                         "conf": float(conf[m].mean()), "acc": float(correct[m].mean())})
    return float(ece), bins


def risk_coverage(score, correct) -> dict:
    """Sort by score (high first); coverage = share reported, risk = error rate among reported."""
    score, correct = np.asarray(score, float), np.asarray(correct, float)
    order = np.argsort(-score)
    c = correct[order]
    n = np.arange(1, len(c) + 1)
    risk = 1 - np.cumsum(c) / n
    coverage = n / len(c)
    trapz = getattr(np, "trapezoid", None) or np.trapz
    aurc = float(trapz(risk, coverage)) if len(c) > 1 else float(risk.mean())
    return {"coverage": coverage.tolist(), "risk": risk.tolist(), "aurc": aurc}


def ood_auroc(scores_in, scores_out) -> float:
    from sklearn.metrics import roc_auc_score

    y = np.r_[np.zeros(len(scores_in)), np.ones(len(scores_out))]
    return float(roc_auc_score(y, np.r_[scores_in, scores_out]))


def priority_agreement(a, b) -> float:
    from sklearn.metrics import cohen_kappa_score

    return float(cohen_kappa_score(a, b, labels=["Low", "Medium", "High"], weights="linear"))
