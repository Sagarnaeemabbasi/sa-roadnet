"""Evaluate SA-RoadNet against the detector-only baseline on a labelled YOLO image set.

    python scripts/evaluate.py --weights weights/best.pt --images data/rdd2022_yolo/images/test \
        --config configs/tuned.yaml [--ood-images data/karachi/frames] --out outputs/eval_test

Perception runs once; decisions are re-run for every ablation setting (proposal Sec. 7.4).
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402

from sa_roadnet.bayes.self_assessment import SelfAssessmentBN  # noqa: E402
from sa_roadnet.config import load_config  # noqa: E402
from sa_roadnet.evaluation import baseline_summary, collect, decide_all, list_images, summarise  # noqa: E402
from sa_roadnet.metrics import ood_auroc  # noqa: E402
from sa_roadnet.selfmonitor.surprise import SurpriseModel  # noqa: E402

ABLATIONS = [[], ["proto_self"], ["entropy"], ["surprise"], ["analyzer"]]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--images", type=Path)
    ap.add_argument("--rows", type=Path, help="reuse cached rows.json (offline re-evaluation, no detector run)")
    ap.add_argument("--config")
    ap.add_argument("--ood-images", type=Path, help="e.g. Karachi frames, for domain-shift AUROC")
    ap.add_argument("--n", type=int)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--baseline-conf", type=float, default=0.25)
    ap.add_argument("--out", type=Path, default=Path("outputs/eval"))
    args = ap.parse_args()

    cfg = load_config(args.config, {"detector": {"weights": args.weights, "device": args.device}})
    smodel = SurpriseModel.load(cfg["surprise"]["stats_path"])
    args.out.mkdir(parents=True, exist_ok=True)
    system, surprise_in = None, []
    if args.rows:
        rows = json.loads(args.rows.read_text())
    else:
        from sa_roadnet.pipeline import SARoadNet
        system = SARoadNet(cfg)
        rows, surprise_in = collect(system, list_images(args.images, args.n), "eval")
        (args.out / "rows.json").write_text(json.dumps(rows, default=float))

    correct = np.array([r["correct"] for r in rows], float)
    util = cfg["decision"]["utilities"]
    results = {"n_images": len({r["image"] for r in rows}), "n_detections": len(rows),
               "baseline": baseline_summary(rows, args.baseline_conf, util), "self_aware": {}}
    for abl in ABLATIONS:
        c = {**cfg, "decision": {**cfg["decision"], "ablate": abl}}
        bn = SelfAssessmentBN.load(c, cfg["decision"]["bn_params"])
        actions, scores, _ = decide_all(rows, c, bn, smodel)
        results["self_aware"]["full" if not abl else "minus_" + "+".join(abl)] = summarise(actions, scores, correct, util)

    if args.ood_images and surprise_in and system is not None:
        _, surprise_out = collect(system, list_images(args.ood_images, args.n), "ood")
        if surprise_out:
            results["ood_auroc_surprise"] = ood_auroc(surprise_in, surprise_out)

    (args.out / "results.json").write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
