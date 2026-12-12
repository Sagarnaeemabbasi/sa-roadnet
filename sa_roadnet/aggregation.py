"""Merge detections of the same physical damage across consecutive sampled frames."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .perception.detector import box_iou


@dataclass
class Track:
    track_id: int
    members: list[tuple[int, int]] = field(default_factory=list)   # (sample_idx, det_idx)
    last_box: list[float] | None = None
    last_seen: int = -1
    cls_votes: dict = field(default_factory=dict)

    @property
    def frames_seen(self) -> int:
        return len({s for s, _ in self.members})

    @property
    def cls(self) -> str:
        return max(self.cls_votes, key=self.cls_votes.get)


def build_tracks(frames: list[list], frame_hw: tuple[int, int], iou_thr: float, max_gap: int) -> list[Track]:
    """Greedy IoU / centre-distance tracker. ``frames[s]`` is the detection list of sample s."""
    diag = float(np.hypot(*frame_hw))
    tracks: list[Track] = []
    for s, dets in enumerate(frames):
        active = [t for t in tracks if s - t.last_seen <= max_gap + 1]
        used = set()
        for d_idx in sorted(range(len(dets)), key=lambda i: -dets[i].conf):
            d = dets[d_idx]
            best, best_score = None, 0.0
            for t in active:
                if id(t) in used:
                    continue
                iou = box_iou(np.array([d.box]), np.array([t.last_box]))[0, 0]
                ca = np.array([(d.box[0] + d.box[2]) / 2, (d.box[1] + d.box[3]) / 2])
                cb = np.array([(t.last_box[0] + t.last_box[2]) / 2, (t.last_box[1] + t.last_box[3]) / 2])
                close = np.linalg.norm(ca - cb) / diag < 0.08 and d.cls_name in t.cls_votes
                score = iou if iou >= iou_thr else (0.01 if close else 0.0)
                if score > best_score:
                    best, best_score = t, score
            if best is None:
                best = Track(track_id=len(tracks))
                tracks.append(best)
            used.add(id(best))
            best.members.append((s, d_idx))
            best.last_box, best.last_seen = d.box, s
            best.cls_votes[d.cls_name] = best.cls_votes.get(d.cls_name, 0) + d.conf
    return tracks
