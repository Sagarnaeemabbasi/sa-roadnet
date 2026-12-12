"""Shared evaluation helpers: collect raw signals on labelled images once, then
re-discretise / re-decide cheaply for tuning, ablation and testing."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

from .bayes.self_assessment import SelfAssessmentBN, confidence_state
from .metrics import expected_calibration_error, risk_coverage
from .perception.detector import box_iou
from .selfmonitor import analyzers, proto_self, surprise as surprise_mod

IMG_EXT = (".jpg", ".jpeg", ".png")


def list_images(d: Path, n: int | None = None, seed: int = 0) -> list[Path]:
    imgs = sorted(p for p in Path(d).iterdir() if p.suffix.lower() in IMG_EXT)
    if n and n < len(imgs):
        rng = np.random.default_rng(seed)
        imgs = [imgs[i] for i in sorted(rng.choice(len(imgs), n, replace=False))]
    return imgs


def load_gt(img_path: Path, hw) -> tuple[np.ndarray, np.ndarray]:
    """YOLO labels from .../labels/<split>/<stem>.txt (or a sibling labels folder)."""
    cands = [img_path.parent.parent.parent / "labels" / img_path.parent.name / f"{img_path.stem}.txt",
             img_path.parent.parent / "labels" / f"{img_path.stem}.txt"]
    lbl = next((c for c in cands if c.exists()), None)
    rows = [list(map(float, l.split())) for l in lbl.read_text().splitlines() if l.strip()] if lbl else []
    h, w = hw
    boxes = np.array([[(x - bw / 2) * w, (y - bh / 2) * h, (x + bw / 2) * w, (y + bh / 2) * h]
                      for _, x, y, bw, bh in rows]).reshape(-1, 4)
    return boxes, np.array([int(r[0]) for r in rows], dtype=int)


def collect(system, images: list[Path], desc: str = "perceive") -> tuple[list[dict], list[float]]:
    """Run perception + self-monitoring once; store raw (continuous) signals per detection."""
    rows, surprises = [], []
    for p in tqdm(images, desc=desc):
        frame = cv2.imread(str(p))
        if frame is None:
            continue
        a = system.analyse_frame(frame)
        if a["surprise"] is not None:
            surprises.append(a["surprise"])
        gt_b, gt_c = load_gt(p, frame.shape[:2])
        used = set()
        for x in sorted(a["dets"], key=lambda x: -x["det"].conf):
            d = x["det"]
            ious = box_iou(np.array([d.box]), gt_b)[0] if len(gt_b) else np.array([])
            ok = False
            for j in np.argsort(-ious):
                if ious[j] >= 0.5 and gt_c[j] == d.cls and j not in used:
                    used.add(j)
                    ok = True
                    break
            rows.append({
                "image": p.name, "cls": d.cls_name, "conf": d.conf, "conf_mean": d.conf_mean,
                "entropy": d.entropy, "relevance": x["relevance"], "relevance_grad": x.get("relevance_grad"),
                "surprise": a["surprise"],
                **a["proto_self"],
                "confirmed": system._attention_zoom(frame, d.box, d.cls_name),
                "correct": ok,
            })
    return rows, surprises


def evidence_of(row: dict, cfg: dict, smodel) -> dict:
    state = proto_self.ProtoSelfState(row["brightness"], row["blur"], row.get("motion"))
    ev = proto_self.discretise(state, cfg)
    ev["Confidence"] = confidence_state(row["conf_mean"], cfg)
    ev |= surprise_mod.discretise(row["surprise"], row["entropy"], smodel, cfg)
    ev |= analyzers.discretise(row["relevance"], cfg)
    return ev


def decide_all(rows: list[dict], cfg: dict, bn: SelfAssessmentBN, smodel) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    actions, scores, evs = [], [], []
    for r in rows:
        ev = evidence_of(r, cfg, smodel)
        dec = bn.decide(ev)
        if dec["action"] == "Recheck":
            ev = {**ev, "Confirmation": "Confirmed" if r["confirmed"] else "NotConfirmed"}
            dec = bn.decide(ev, rechecks_done=1)
        actions.append(dec["action"])
        scores.append(dec["reliability_score"])
        evs.append(ev)
    return np.array(actions), np.array(scores), evs


def realised_utility(actions: np.ndarray, correct: np.ndarray, utilities: dict) -> float:
    """Mean utility actually obtained if a correct detection = Reliability High, wrong = Low."""
    u = [utilities[a]["High" if c else "Low"] for a, c in zip(actions, correct)]
    return float(np.mean(u)) if u else 0.0


def summarise(actions, scores, correct, utilities) -> dict:
    rep = actions == "Report"
    wrong = correct == 0
    return {
        "reported": int(rep.sum()), "coverage": float(rep.mean()) if len(rep) else 0.0,
        "precision": float(correct[rep].mean()) if rep.any() else None,
        "errors_caught": float((~rep & wrong).sum() / max(1, wrong.sum())),
        "deferred_share": float((actions == "Defer").mean()) if len(actions) else 0.0,
        "ece_reliability": expected_calibration_error(scores, correct)[0],
        "aurc_reliability": risk_coverage(scores, correct)["aurc"],
        "realised_utility": realised_utility(actions, correct, utilities),
    }


def baseline_summary(rows: list[dict], conf_thr: float, utilities: dict) -> dict:
    correct = np.array([r["correct"] for r in rows], float)
    conf = np.array([r["conf"] for r in rows])
    rep = conf >= conf_thr
    actions = np.where(rep, "Report", "Defer")   # detector-only: below threshold = silently dropped
    return {
        "reported": int(rep.sum()), "coverage": float(rep.mean()) if len(rep) else 0.0,
        "precision": float(correct[rep].mean()) if rep.any() else None,
        "ece_conf": expected_calibration_error(conf, correct)[0],
        "aurc_conf": risk_coverage(conf, correct)["aurc"],
        "realised_utility_if_dropped_counts_as_defer": realised_utility(actions, correct, utilities),
    }
