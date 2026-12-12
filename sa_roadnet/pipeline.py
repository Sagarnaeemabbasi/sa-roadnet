"""SA-RoadNet pipeline: video -> self-assessed, prioritised road-damage report.

Stages (proposal Sec. 7.1):
  1. frame sampling
  2. perception (YOLOv8 + MC dropout + TTA)
  3. self-monitoring (proto-self, entropy, surprise, analyzer relevance)
  4. Bayesian inference: Reliability -> Report / Re-check / Defer, then RepairPriority
  5. aggregation of the same damage across frames, and report writing
"""
from __future__ import annotations

import csv
import json
import shutil
import time
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np

from .aggregation import build_tracks
from .selfmonitor.coverage import coverage_gaps, frame_check
from .bayes.priority import DAMAGE_LABELS, PriorityBN
from .bayes.self_assessment import SelfAssessmentBN, confidence_state
from .memory import Memory
from .perception.detector import Detector, box_iou
from .selfmonitor import analyzers, proto_self, surprise as surprise_mod


class SARoadNet:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.detector = Detector(cfg)
        self.surprise = surprise_mod.SurpriseModel.load(cfg["surprise"]["stats_path"])
        self.sa_bn = SelfAssessmentBN.load(cfg, cfg["decision"]["bn_params"])
        self.pri_bn = PriorityBN(cfg)
        self.memory = Memory(cfg["memory"]["db_path"])
        self.privacy = None
        if cfg.get("privacy", {}).get("enabled"):
            from .privacy import PrivacyFilter
            self.privacy = PrivacyFilter(cfg)

    # ----------------------------------------------------------- per frame
    def analyse_frame(self, frame: np.ndarray, prev_native: np.ndarray | None = None) -> dict:
        """Perception + self-monitoring for one frame. Returns all signals and evidence."""
        state = proto_self.measure(frame, prev_native)
        fr = self.detector.detect(frame)
        s_score = self.surprise.score(fr.feature) if (self.surprise and fr.feature is not None) else None
        frame_hw = frame.shape[:2]
        input_hw = tuple(fr.input_tensor.shape[2:]) if fr.input_tensor is not None else frame_hw

        cam_small = None
        heat = None
        if fr.detections and fr.cam_activation is not None:
            cam_small = analyzers.eigen_cam(fr.cam_activation)
            heat = analyzers.to_frame(cam_small, input_hw, frame_hw)

        base_ev = proto_self.discretise(state, self.cfg)
        dets = []
        road_top = self.cfg["analyzer"]["road_top_fraction"]
        want_grad = self.cfg["analyzer"]["method"] == "gradcam" or self.cfg["analyzer"].get("also_gradcam")
        for d in fr.detections:
            det_heat, grad_ratio = heat, None
            if want_grad and fr.input_tensor is not None:
                try:
                    gc = analyzers.grad_cam(self.detector.net, self.cfg["analyzer"]["layer"], fr.input_tensor,
                                            analyzers.frame_to_input_box(d.box, input_hw, frame_hw), d.cls)
                    grad_heat = analyzers.to_frame(gc, input_hw, frame_hw)
                    grad_ratio = analyzers.on_road_relevance(grad_heat, d.box, road_top)
                    if self.cfg["analyzer"]["method"] == "gradcam":
                        det_heat = grad_heat
                except Exception as e:  # keep running with Eigen-CAM
                    print(f"[warn] Grad-CAM failed ({e}); using Eigen-CAM")
            ratio = analyzers.on_road_relevance(det_heat, d.box, road_top) if det_heat is not None else None
            ev = dict(base_ev)
            ev["Confidence"] = confidence_state(d.conf_mean, self.cfg)
            ev |= surprise_mod.discretise(s_score, d.entropy, self.surprise, self.cfg)
            ev |= analyzers.discretise(ratio, self.cfg)
            dets.append({"det": d, "relevance": ratio, "relevance_grad": grad_ratio, "evidence": ev})
        return {"proto_self": asdict(state), "surprise": s_score, "dets": dets,
                "cam_small": cam_small, "input_hw": input_hw, "infer_ms": fr.infer_ms}

    # ------------------------------------------------------------ epistemic
    def _attention_zoom(self, frame: np.ndarray, box: list[float], cls_name: str) -> bool:
        """Haykin attention: re-examine a 2x crop around an uncertain box at full detector resolution."""
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = box
        bw, bh = x2 - x1, y2 - y1
        cx1, cy1 = int(max(0, x1 - bw / 2)), int(max(0, y1 - bh / 2))
        cx2, cy2 = int(min(w, x2 + bw / 2)), int(min(h, y2 + bh / 2))
        crop = frame[cy1:cy2, cx1:cx2]
        if crop.size == 0 or min(crop.shape[:2]) < 16:
            return False
        res = self.detector.detect(crop, mc=False)       # a second, closer look
        target = np.array([[x1 - cx1, y1 - cy1, x2 - cx1, y2 - cy1]])
        for d in res.detections:
            if d.cls_name == cls_name and box_iou(target, np.array([d.box]))[0, 0] > 0.1 and d.conf >= 0.25:
                return True
        return False

    def decide(self, evidence: dict, recheck_fn=None) -> tuple[dict, list[dict]]:
        """Executive: decide, and if the decision is Re-check, gather Confirmation and decide again."""
        trace = []
        dec = self.sa_bn.decide(evidence, rechecks_done=0)
        trace.append({"step": "initial", **_slim(dec)})
        rechecks = 0
        while dec["action"] == "Recheck" and recheck_fn is not None:
            confirmed = recheck_fn()
            evidence = {**evidence, "Confirmation": "Confirmed" if confirmed else "NotConfirmed"}
            rechecks += 1
            dec = self.sa_bn.decide(evidence, rechecks_done=rechecks)
            trace.append({"step": f"recheck_{rechecks}", "confirmed": confirmed, **_slim(dec)})
        if dec["action"] == "Recheck":          # no way to re-check -> defer to human
            dec["action"] = "Defer"
        return dec, trace

    # --------------------------------------------------------------- video
    def process_video(self, video: str | Path, gpx: str | None = None, gps_offset: float = 0.0,
                      road_class: str | None = None) -> dict:
        video = Path(video)
        cap = cv2.VideoCapture(str(video))
        if not cap.isOpened():
            raise FileNotFoundError(f"Cannot open video: {video}")
        native_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        step = max(1, round(native_fps / self.cfg["video"]["sample_fps"]))
        max_frames = self.cfg["video"]["max_frames"]
        road_class = road_class or self.cfg["priority"]["default_road_class"]
        track = None
        if gpx:
            from .geo import GpxTrack
            track = GpxTrack(gpx, gps_offset)

        run_id = time.strftime("%Y%m%d-%H%M%S") + "_" + video.stem
        run_dir = Path(self.cfg["output"]["dir"]) / run_id
        (run_dir / "frames").mkdir(parents=True, exist_ok=True)
        (run_dir / "items").mkdir(exist_ok=True)
        (run_dir / "_raw").mkdir(exist_ok=True)       # unblurred frames, deleted at end of run
        self.memory.start_run(run_id, str(video))

        samples, prev, idx = [], None, 0
        t_start = time.perf_counter()
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if idx % step == 0:
                a = self.analyse_frame(frame, prev)
                a["frame_idx"], a["time_s"] = idx, idx / native_fps
                name = f"{len(samples):05d}.jpg"
                raw_path = run_dir / "_raw" / name
                cv2.imwrite(str(raw_path), frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
                stored, a["privacy_regions"] = self.privacy.apply(frame) if self.privacy else (frame, 0)
                fpath = run_dir / "frames" / name
                cv2.imwrite(str(fpath), stored, [cv2.IMWRITE_JPEG_QUALITY, 85])
                a["frame_path"], a["raw_path"] = str(fpath), str(raw_path)
                samples.append(a)
                print(f"\r[perceive] sample {len(samples)} (frame {idx}) dets={len(a['dets'])} "
                      f"{a['infer_ms']:.0f} ms", end="", flush=True)
                if max_frames and len(samples) >= max_frames:
                    break
            prev = frame
            idx += 1
        cap.release()
        print()
        frame_hw = (int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)), int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)))
        if samples:
            frame_hw = cv2.imread(samples[0]["frame_path"]).shape[:2]

        tracks = build_tracks([[x["det"] for x in s["dets"]] for s in samples], frame_hw,
                              self.cfg["aggregation"]["track_iou"], self.cfg["aggregation"]["track_max_gap"])
        window = self.cfg["decision"]["recheck_window"]
        items = []
        for t in tracks:
            s_idx, d_idx = max(t.members, key=lambda m: samples[m[0]]["dets"][m[1]]["det"].conf)
            s = samples[s_idx]
            rep = s["dets"][d_idx]
            d = rep["det"]

            def recheck(t=t, s_idx=s_idx, d=d):
                neighbours = [m for m in t.members if m[0] != s_idx and abs(m[0] - s_idx) <= window]
                if neighbours:
                    return True
                frame = cv2.imread(samples[s_idx]["raw_path"])
                return self._attention_zoom(frame, d.box, d.cls_name)

            dec, trace = self.decide(rep["evidence"], recheck)
            area = (d.box[2] - d.box[0]) * (d.box[3] - d.box[1]) / (frame_hw[0] * frame_hw[1])
            pri = self.pri_bn.assess(self.pri_bn.evidence(t.cls, area, t.frames_seen, road_class))
            lat, lon = track.at(s["time_s"]) if track else (None, None)

            item = {
                "item_id": f"{run_id}_{t.track_id}", "track_id": t.track_id,
                "frame_idx": s["frame_idx"], "time_s": round(s["time_s"], 2),
                "cls": t.cls, "damage": DAMAGE_LABELS.get(t.cls, t.cls),
                "box": [round(v, 1) for v in d.box], "frames_seen": t.frames_seen,
                "lat": lat, "lon": lon,
                "action": dec["action"], "reliability_score": round(dec["reliability_score"], 3),
                "reliability": {k: round(v, 3) for k, v in dec["reliability"].items()},
                "severity": pri["severity"], "priority": pri["priority"],
                "priority_score": round(pri["priority_score"], 3),
                "signals": {"conf": round(d.conf, 3), "conf_mean": round(d.conf_mean, 3),
                            "conf_std": round(d.conf_std, 3), "entropy": round(d.entropy, 3),
                            "hit_rate": round(d.hit_rate, 3), "class_probs": d.class_probs,
                            "surprise": None if s["surprise"] is None else round(s["surprise"], 2),
                            "relevance": None if rep["relevance"] is None else round(rep["relevance"], 3),
                            **{k: round(v, 2) if isinstance(v, float) else v for k, v in s["proto_self"].items()}},
                "evidence": dec["evidence_used"], "decision_trace": trace,
            }
            if self.cfg["output"]["save_heatmaps"]:
                item["image"] = self._save_item_image(run_dir, item, s, frame_hw)
            items.append(item)
            self.memory.log_item(run_id, item)

        for s in samples:
            s["unreliable"] = frame_check(s["proto_self"], s["surprise"], self.surprise, self.cfg)
        gaps = coverage_gaps([s["time_s"] for s in samples], [s["unreliable"] for s in samples], self.cfg, track)
        report = self._write_report(run_dir, run_id, video, items, samples, time.perf_counter() - t_start, gaps)
        shutil.rmtree(run_dir / "_raw", ignore_errors=True)
        self.memory.finish_run(run_id, len(samples), report["summary"])
        return report

    # ------------------------------------------------------------- outputs
    def _save_item_image(self, run_dir: Path, item: dict, s: dict, frame_hw) -> str:
        frame = cv2.imread(s["frame_path"])
        if s["cam_small"] is not None:
            frame = analyzers.overlay(frame, analyzers.to_frame(s["cam_small"], s["input_hw"], frame_hw))
        x1, y1, x2, y2 = map(int, item["box"])
        colour = {"Report": (0, 200, 0), "Defer": (0, 140, 255)}.get(item["action"], (200, 200, 200))
        cv2.rectangle(frame, (x1, y1), (x2, y2), colour, 3)
        label = f"{item['cls']} {item['action']} rel={item['reliability_score']:.2f} pri={item['priority']}"
        cv2.putText(frame, label, (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, colour, 2)
        path = run_dir / "items" / f"track_{item['track_id']:03d}.jpg"
        cv2.imwrite(str(path), frame)
        return str(path)

    def _write_report(self, run_dir, run_id, video, items, samples, seconds, gaps=()) -> dict:
        order = {"High": 0, "Medium": 1, "Low": 2}
        reported = sorted([i for i in items if i["action"] == "Report"],
                          key=lambda i: (order[i["priority"]], -i["priority_score"]))
        deferred = [i for i in items if i["action"] == "Defer"]
        baseline = sum(1 for i in items if i["signals"]["conf"] >= 0.25)
        summary = {
            "run_id": run_id, "video": str(video), "frames_analysed": len(samples),
            "processing_seconds": round(seconds, 1), "damage_items": len(items),
            "reported": len(reported), "deferred_to_human": len(deferred),
            "baseline_reports_conf_0.25": baseline,
            "priority_counts": {p: sum(1 for i in reported if i["priority"] == p) for p in order},
            "frames_poor_lighting": sum(1 for s in samples if not (
                self.cfg["proto_self"]["brightness_low"] <= s["proto_self"]["brightness"]
                <= self.cfg["proto_self"]["brightness_high"])),
            "privacy_regions_blurred": sum(s.get("privacy_regions", 0) for s in samples),
            "frames_blurry": sum(1 for s in samples if s["proto_self"]["blur"] < self.cfg["proto_self"]["blur_threshold"]),
            "frames_unreliable": sum(1 for s in samples if s.get("unreliable")),
            "share_reliably_inspected": round(
                1 - sum(1 for s in samples if s.get("unreliable")) / max(1, len(samples)), 3),
            "coverage_gaps": len(gaps),
            "past_accuracy_by_class": self.memory.error_history(),
        }
        report = {"summary": summary, "reported": reported, "review_queue": deferred,
                  "coverage_gaps": list(gaps)}
        (run_dir / "report.json").write_text(json.dumps(report, indent=2, default=float))

        cols = ["item_id", "action", "priority", "priority_score", "severity", "cls", "damage",
                "reliability_score", "frames_seen", "time_s", "lat", "lon", "image"]
        with open(run_dir / "report.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
            w.writeheader()
            w.writerows(reported + deferred)
        with open(run_dir / "review_queue.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["item_id", "cls", "reliability_score", "priority", "image",
                                              "correct", "true_cls", "true_priority", "note"],
                               extrasaction="ignore")
            w.writeheader()
            for i in deferred + reported:
                w.writerow({**i, "correct": "", "true_cls": "", "true_priority": "", "note": ""})

        lines = [f"# SA-RoadNet report: {video.name}", "",
                 f"Frames analysed: {len(samples)} | damage items: {len(items)} | "
                 f"reported: {len(reported)} | deferred to human: {len(deferred)} | "
                 f"baseline (conf>=0.25) would report: {baseline}", "",
                 f"Reliably inspected: {summary['share_reliably_inspected'] * 100:.0f}% of frames | "
                 f"stretches to re-record: {len(gaps)}", "",
                 "## Repair priority list", "",
                 "| # | Priority | Damage | Reliability | Seen in frames | Time (s) | Location |",
                 "|---|---|---|---|---|---|---|"]
        for n, i in enumerate(reported, 1):
            loc = f"{i['lat']:.5f}, {i['lon']:.5f}" if i["lat"] is not None else "-"
            lines.append(f"| {n} | {i['priority']} | {i['damage']} | {i['reliability_score']:.2f} | "
                         f"{i['frames_seen']} | {i['time_s']} | {loc} |")
        lines += ["", "## Deferred to human review", ""]
        lines += [f"- {i['item_id']}: {i['damage']} (reliability {i['reliability_score']:.2f}) "
                  f"at {i['time_s']} s" for i in deferred] or ["- none"]
        lines += ["", "## Stretches not reliably inspected (re-record)", ""]
        for g in gaps:
            loc = ""
            if g.get("start_latlon") and g["start_latlon"][0] is not None:
                loc = f" from {g['start_latlon'][0]:.5f}, {g['start_latlon'][1]:.5f}"
            why = ", ".join(f"{k} ({v})" for k, v in g["reasons"].items())
            lines.append(f"- {g['start_s']} s - {g['end_s']} s{loc}: {g['unreliable_frames']} unreliable frames; {why}")
        if not gaps:
            lines.append("- none")
        (run_dir / "report.md").write_text("\n".join(lines), encoding="utf-8")
        print(f"[done] {run_dir}")
        return report


def _slim(dec: dict) -> dict:
    return {"action": dec["action"], "reliability_score": round(dec["reliability_score"], 3),
            "expected_utility": {k: round(v, 2) for k, v in dec["expected_utility"].items()}}
