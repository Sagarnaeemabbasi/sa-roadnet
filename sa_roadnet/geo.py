"""Optional GPS support: interpolate positions from a GPX track recorded alongside the video."""
from __future__ import annotations

from pathlib import Path

import numpy as np


class GpxTrack:
    def __init__(self, path: str | Path, offset_s: float = 0.0):
        """``offset_s`` = seconds between the first GPX point and the start of the video."""
        import gpxpy

        gpx = gpxpy.parse(Path(path).read_text())
        pts = [p for trk in gpx.tracks for seg in trk.segments for p in seg.points if p.time]
        if not pts:
            raise ValueError(f"No timestamped points in {path}")
        t0 = pts[0].time
        self.t = np.array([(p.time - t0).total_seconds() for p in pts]) - offset_s
        self.lat = np.array([p.latitude for p in pts])
        self.lon = np.array([p.longitude for p in pts])

    def at(self, time_s: float) -> tuple[float, float]:
        return float(np.interp(time_s, self.t, self.lat)), float(np.interp(time_s, self.t, self.lon))
