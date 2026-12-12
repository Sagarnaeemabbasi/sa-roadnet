"""Tune discretisation thresholds and learn BN CPTs on the labelled VALIDATION split.

1. Perception runs once; raw signals are cached (val_rows.json), or reused with --rows.
2. Confidence bins = quantiles of the validation confidence distribution.
3. Remaining thresholds: grid search, each candidate scored by 2-fold cross-validation
   (EM fitted on one half, realised decision utility measured on the other half).
4. Final CPTs: EM on all validation detections (Dirichlet prior = domain knowledge).

    python scripts/tune.py --weights weights/best.pt --images data/rdd2022_yolo/images/val --n 1000 --device 0
    python scripts/tune.py --weights weights/best.pt --rows results/full_v4/out/val_rows.json   # offline
Outputs: configs/tuned.yaml, weights/self_assessment_cpts.json, weights/tuning_report.json
"""
import argparse
import itertools
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
import yaml  # noqa: E402

from sa_roadnet.bayes.self_assessment import SelfAssessmentBN  # noqa: E402
from sa_roadnet.config import DEFAULT_CONFIG, ROOT, load_config  # noqa: E402
from sa_roadnet.evaluation import collect, decide_all, evidence_of, list_images, summarise  # noqa: E402
from sa_roadnet.selfmonitor.surprise import SurpriseModel  # noqa: E402

GRID = {
    "entropy_high": [0.15, 0.3, 0.45],
    "relevance_on_target": [0.25, 0.3, 0.4],
    "blur_threshold": [50.0, 100.0, 200.0],
}


def apply(cfg: dict, p: dict) -> dict:
    c = json.loads(json.dumps(cfg))
    c["decision"]["conf_bins"] = p["conf_bins"]
    c["surprise"]["entropy_high"] = p["entropy_high"]
    c["analyzer"]["relevance_on_target"] = p["relevance_on_target"]
    c["proto_self"]["blur_threshold"] = p["blur_threshold"]
    return c


def records(rows, cfg, smodel):
    return [{"correct": r["correct"], "evidence": {
        **evidence_of(r, cfg, smodel), "Confirmation": "Confirmed" if r["confirmed"] else "NotConfirmed"}}
        for r in rows]


def fit(rows, cfg, smodel) -> SelfAssessmentBN:
    bn = SelfAssessmentBN(cfg)                       # start from domain-knowledge priors
    bn.fit_em(records(rows, cfg, smodel))
    return bn


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--images", type=Path)
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--rows", type=Path, help="reuse cached val_rows.json instead of running perception")
    ap.add_argument("--stats", help="feature_stats.npz to use (default from config)")
    ap.add_argument("--out-config", type=Path, default=ROOT / "configs" / "tuned.yaml")
    ap.add_argument("--out-cpts", type=Path, default=ROOT / "weights" / "self_assessment_cpts.json")
    args = ap.parse_args()

    over = {"detector": {"weights": args.weights, "device": args.device},
            "decision": {"bn_params": str(ROOT / "weights" / "_none.json")}}
    if args.stats:
        over["surprise"] = {"stats_path": args.stats}
    cfg = load_config(DEFAULT_CONFIG, over)          # tune from defaults, not a previous tuned.yaml
    smodel = SurpriseModel.load(cfg["surprise"]["stats_path"])
    if args.rows:
        rows = json.loads(args.rows.read_text())
    else:
        from sa_roadnet.pipeline import SARoadNet
        rows, _ = collect(SARoadNet(cfg), list_images(args.images, args.n), "tune/val")
        args.out_cpts.parent.mkdir(parents=True, exist_ok=True)
        (args.out_cpts.parent / "val_rows.json").write_text(json.dumps(rows, default=float))
    util = cfg["decision"]["utilities"]
    correct = np.array([r["correct"] for r in rows], float)
    print(f"{len(rows)} detections, {correct.mean():.3f} correct at detector conf >= {cfg['detector']['conf']}")

    conf = np.array([r["conf_mean"] for r in rows])
    conf_bins = [round(float(q), 3) for q in np.quantile(conf, [0.8, 0.6, 0.4, 0.2])]
    rng = np.random.default_rng(0)
    images = sorted({r["image"] for r in rows})
    fold_a = set(rng.choice(images, len(images) // 2, replace=False))   # split by image, not detection
    A = [r for r in rows if r["image"] in fold_a]
    B = [r for r in rows if r["image"] not in fold_a]

    def cv_utility(c):
        us = []
        for tr, te in ((A, B), (B, A)):
            bn = fit(tr, c, smodel)
            acts, _, _ = decide_all(te, c, bn, smodel)
            us.append(summarise(acts, np.zeros(len(te)), np.array([r["correct"] for r in te], float), util)
                      ["realised_utility"])
        return float(np.mean(us))

    best, best_u = None, -1e9
    for vals in itertools.product(*GRID.values()):
        p = {"conf_bins": conf_bins, **dict(zip(GRID, vals))}
        u = cv_utility(apply(cfg, p))
        if u > best_u:
            best, best_u = p, u
    tuned_cfg = apply(cfg, best)

    prior_bn = SelfAssessmentBN(tuned_cfg)
    acts, scores, _ = decide_all(B, tuned_cfg, prior_bn, smodel)
    prior_on_b = summarise(acts, scores, np.array([r["correct"] for r in B], float), util)
    bn_a = fit(A, tuned_cfg, smodel)
    acts, scores, _ = decide_all(B, tuned_cfg, bn_a, smodel)
    em_on_b = summarise(acts, scores, np.array([r["correct"] for r in B], float), util)

    bn = fit(rows, tuned_cfg, smodel)
    bn.save(args.out_cpts)
    overrides = {"decision": {"conf_bins": best["conf_bins"],
                              "bn_params": (Path("weights") / args.out_cpts.name).as_posix()},
                 "surprise": {"entropy_high": best["entropy_high"]},
                 "analyzer": {"relevance_on_target": best["relevance_on_target"]},
                 "proto_self": {"blur_threshold": best["blur_threshold"]}}
    args.out_config.write_text("# Tuned on RDD2022 validation split by scripts/tune.py\n" + yaml.safe_dump(overrides))
    report = {"n_detections": len(rows), "best_thresholds": best, "cv_utility": best_u,
              "fold_B_prior_cpts": prior_on_b, "fold_B_em_cpts_fitted_on_A": em_on_b,
              "learned_cpts": {k: np.round(v, 3).tolist() for k, v in bn.cpts.items()}}
    (args.out_cpts.parent / "tuning_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({k: v for k, v in report.items() if k != "learned_cpts"}, indent=2))


if __name__ == "__main__":
    main()
