"""Command line interface.

    python -m sa_roadnet run  path/to/video.mp4 [--weights weights/best.pt] [--gpx track.gpx]
    python -m sa_roadnet review outputs/<run_id>/review_queue.csv
"""
from __future__ import annotations

import argparse
import csv

from .config import load_config


def cmd_run(args) -> None:
    from .pipeline import SARoadNet

    overrides: dict = {"detector": {}, "video": {}}
    if args.weights:
        overrides["detector"]["weights"] = args.weights
    if args.device:
        overrides["detector"]["device"] = args.device
    if args.max_frames:
        overrides["video"]["max_frames"] = args.max_frames
    if args.sample_fps:
        overrides["video"]["sample_fps"] = args.sample_fps
    cfg = load_config(args.config, overrides)
    report = SARoadNet(cfg).process_video(args.video, gpx=args.gpx, gps_offset=args.gps_offset,
                                          road_class=args.road_class)
    s = report["summary"]
    print(f"Reported {s['reported']} | deferred {s['deferred_to_human']} | "
          f"priority {s['priority_counts']} | baseline would report {s['baseline_reports_conf_0.25']}")


def cmd_review(args) -> None:
    """Import a filled-in review_queue.csv and update the self-assessment BN (feedback link)."""
    from .bayes.self_assessment import SelfAssessmentBN
    from .memory import Memory

    cfg = load_config(args.config)
    mem = Memory(cfg["memory"]["db_path"])
    n = 0
    with open(args.csv, newline="") as f:
        for row in csv.DictReader(f):
            v = (row.get("correct") or "").strip().lower()
            if v not in ("y", "yes", "1", "true", "n", "no", "0", "false"):
                continue
            mem.add_review(row["item_id"], v in ("y", "yes", "1", "true"),
                           row.get("true_cls") or None, row.get("true_priority") or None, row.get("note", ""))
            n += 1
    records = mem.reviewed_records()
    bn = SelfAssessmentBN(cfg)                    # start from domain-knowledge priors
    bn.update_from_reviews(records)
    bn.save(cfg["decision"]["bn_params"])
    print(f"Imported {n} reviews; BN updated from {len(records)} total reviews -> {cfg['decision']['bn_params']}")
    print("Accuracy by class from memory:", mem.error_history())


def main() -> None:
    ap = argparse.ArgumentParser(prog="sa_roadnet")
    sub = ap.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="analyse a road video")
    r.add_argument("video")
    r.add_argument("--config")
    r.add_argument("--weights")
    r.add_argument("--device", help="cpu or 0 for GPU")
    r.add_argument("--gpx", help="optional GPX track recorded during the drive")
    r.add_argument("--gps-offset", type=float, default=0.0, help="seconds from first GPX point to video start")
    r.add_argument("--road-class", choices=["Main", "Secondary", "Street"])
    r.add_argument("--max-frames", type=int)
    r.add_argument("--sample-fps", type=float)
    r.set_defaults(func=cmd_run)

    v = sub.add_parser("review", help="import reviewer labels from a review_queue.csv")
    v.add_argument("csv")
    v.add_argument("--config")
    v.set_defaults(func=cmd_review)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
