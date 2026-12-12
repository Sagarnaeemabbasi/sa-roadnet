"""Frame/segment-level self-assessment: "was this stretch of road inspected reliably?"

Per-detection decisions cannot recover damage the detector never saw. Under bad
conditions (night, blur, compression, haze) the main failure is missed damage, and the
robustness test showed that the surprise signal flags such frames with AUROC 0.87-0.98.
So the system also judges each frame as a whole and reports stretches it could not
inspect reliably, recommending re-recording (Friston: high free energy -> the model
should not trust its own perception there; Damasio: proto-self body-state check).

A frame is unreliable when any of:
  * surprise > surprise_factor * training-quantile threshold   (unfamiliar input)
  * brightness outside [brightness_low, brightness_high]       (lighting)
  * blur (Laplacian variance) < blur_threshold                 (sharpness)
Consecutive unreliable frames (allowing ``max_gap`` reliable frames inside) of at least
``min_frames`` form a coverage gap.
"""
from __future__ import annotations


def frame_check(proto: dict, surprise: float | None, smodel, cfg: dict) -> list[str]:
    """Reasons why a frame is unreliable (empty list = reliable)."""
    ps, cv = cfg["proto_self"], cfg.get("coverage", {})
    reasons = []
    if surprise is not None and smodel is not None and surprise > cv.get("surprise_factor", 1.0) * smodel.threshold:
        reasons.append("unfamiliar")
    b = proto.get("brightness")
    if b is not None and not (ps["brightness_low"] <= b <= ps["brightness_high"]):
        reasons.append("lighting")
    bl = proto.get("blur")
    if cv.get("use_blur", True) and bl is not None and bl < ps["blur_threshold"]:
        reasons.append("blur")
    return reasons


def coverage_gaps(times: list[float], reasons: list[list[str]], cfg: dict, track=None) -> list[dict]:
    """Group unreliable frames into stretches; ``times`` in seconds, one entry per sampled frame."""
    cv = cfg.get("coverage", {})
    min_frames, max_gap = cv.get("min_frames", 2), cv.get("max_gap", 1)
    gaps, cur, gap_run = [], None, 0
    for i, r in enumerate(reasons):
        if r:
            if cur is None:
                cur = {"start": i, "end": i, "n": 0, "why": {}}
            cur["end"], gap_run = i, 0
            cur["n"] += 1
            for x in r:
                cur["why"][x] = cur["why"].get(x, 0) + 1
        elif cur is not None:
            gap_run += 1
            if gap_run > max_gap:
                gaps.append(cur)
                cur, gap_run = None, 0
    if cur is not None:
        gaps.append(cur)
    out = []
    for g in gaps:
        if g["n"] < min_frames:
            continue
        t0, t1 = times[g["start"]], times[g["end"]]
        item = {"start_s": round(t0, 2), "end_s": round(t1, 2), "unreliable_frames": g["n"],
                "reasons": dict(sorted(g["why"].items(), key=lambda kv: -kv[1]))}
        if track is not None:
            item["start_latlon"], item["end_latlon"] = track.at(t0), track.at(t1)
        out.append(item)
    return out
