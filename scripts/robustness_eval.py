"""Offline analysis of the domain-shift robustness run (rows from scripts/robustness.py).

Policies compared on every corrupted TEST set (test images never used for fitting):
  * detector, conf >= 0.25                       (fixed default threshold)
  * detector, conf >= t_clean                    (threshold tuned on clean val to SA's clean coverage)
  * SA-RoadNet A: BN CPTs learned (EM) on CLEAN val only        -> unseen domain shift
  * SA-RoadNet B: BN CPTs learned on clean + corrupted val      -> corruption-aware
plus the precision of confidence ranking at SA's coverage (equal-coverage check), surprise
AUROC (clean vs corrupted images) and per-signal AUROC.

    python scripts/robustness_eval.py --rows-dir results/robust_v1 [--relevance grad|eigen|none]
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

from sa_roadnet.bayes.self_assessment import SelfAssessmentBN  # noqa: E402
from sa_roadnet.config import load_config  # noqa: E402
from sa_roadnet.evaluation import decide_all, evidence_of  # noqa: E402
from sa_roadnet.metrics import expected_calibration_error, ood_auroc  # noqa: E402
from sa_roadnet.selfmonitor.surprise import SurpriseModel  # noqa: E402

CORR = ["clean", "night", "motion_blur", "noise", "jpeg", "haze"]


def load(d: Path, c: str, split: str):
    p = d / f"rows_{c}_{split}.json"
    if not p.exists():
        return [], []
    z = json.loads(p.read_text())
    return z["rows"], z["surprises"]


def use_relevance(rows, mode):
    out = []
    for r in rows:
        r = dict(r)
        r["relevance"] = None if mode == "none" else (r.get("relevance_grad") if mode == "grad" else r["relevance"])
        out.append(r)
    return out


def fit(rows, cfg, sm):
    bn = SelfAssessmentBN(cfg)
    bn.fit_em([{"correct": r["correct"], "evidence": {
        **evidence_of(r, cfg, sm), "Confirmation": "Confirmed" if r["confirmed"] else "NotConfirmed"}} for r in rows])
    return bn


def util(actions, y, U):
    return float(np.mean([U[a]["High" if c else "Low"] for a, c in zip(actions, y)])) if len(y) else 0.0


def prec_at(score, y, cov):
    k = int(round(cov * len(y)))
    return float(y[np.argsort(-score)[:k]].mean()) if k else float("nan")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows-dir", required=True, type=Path)
    ap.add_argument("--relevance", choices=["grad", "eigen", "none"], default="grad")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    cfg = load_config()
    sm = SurpriseModel.load(cfg["surprise"]["stats_path"])
    U = cfg["decision"]["utilities"]
    val = {c: use_relevance(load(args.rows_dir, c, "val")[0], args.relevance) for c in CORR}
    test = {c: use_relevance(load(args.rows_dir, c, "test")[0], args.relevance) for c in CORR}
    surp = {c: load(args.rows_dir, c, "test")[1] for c in CORR}

    bn_a = fit(val["clean"], cfg, sm)
    bn_b = fit([r for c in CORR for r in val[c]], cfg, sm)
    va = val["clean"]
    acts_a_val, _, _ = decide_all(va, cfg, bn_a, sm)
    cov_clean = float(np.mean(acts_a_val == "Report"))
    t_clean = float(np.quantile([r["conf"] for r in va], 1 - cov_clean))

    table, res = [], {"relevance": args.relevance, "t_clean": t_clean, "per_corruption": {}}
    for c in CORR:
        R = test[c]
        if not R:
            continue
        y = np.array([r["correct"] for r in R], float)
        conf = np.array([r["conf"] for r in R])
        entry = {"n_det": len(R), "share_correct": float(y.mean())}
        for name, thr in (("det_0.25", 0.25), ("det_tclean", t_clean)):
            rep = conf >= thr
            entry[name] = {"coverage": float(rep.mean()), "precision": float(y[rep].mean()) if rep.any() else None,
                           "utility": util(np.where(rep, "Report", "Defer"), y, U)}
        entry["ece_conf"] = expected_calibration_error(conf, y)[0]
        for name, bn in (("sa_A_clean_fit", bn_a), ("sa_B_corruption_aware", bn_b)):
            acts, score, _ = decide_all(R, cfg, bn, sm)
            rep = acts == "Report"
            entry[name] = {"coverage": float(rep.mean()), "precision": float(y[rep].mean()) if rep.any() else None,
                           "utility": util(acts, y, U), "ece": expected_calibration_error(score, y)[0],
                           "conf_rank_precision_same_coverage": prec_at(conf, y, rep.mean()),
                           "score_rank_precision_same_coverage": prec_at(score, y, rep.mean())}
        if c != "clean" and surp["clean"] and surp[c]:
            entry["surprise_auroc_vs_clean"] = ood_auroc(surp["clean"], surp[c])
        aucs = {}
        for k in ["conf_mean", "entropy", "surprise", "brightness", "blur", "relevance", "confirmed"]:
            x = np.array([np.nan if r.get(k) is None else float(r[k]) for r in R])
            m = ~np.isnan(x)
            if m.sum() > 10 and len(set(y[m])) > 1:
                aucs[k] = round(float(roc_auc_score(y[m], x[m])), 3)
        entry["signal_auroc"] = aucs
        res["per_corruption"][c] = entry
        a, b = entry["sa_A_clean_fit"], entry["sa_B_corruption_aware"]
        table.append(f"| {c} | {len(R)} | {y.mean():.2f} | {entry['det_0.25']['coverage']:.2f} / {entry['det_0.25']['precision'] or 0:.3f} "
                     f"| {entry['det_tclean']['coverage']:.2f} / {entry['det_tclean']['precision'] or 0:.3f} "
                     f"| {a['coverage']:.2f} / {a['precision'] or 0:.3f} ({a['conf_rank_precision_same_coverage']:.3f}) "
                     f"| {b['coverage']:.2f} / {b['precision'] or 0:.3f} ({b['conf_rank_precision_same_coverage']:.3f}) "
                     f"| {entry['ece_conf']:.3f} / {a['ece']:.3f} / {b['ece']:.3f} "
                     f"| {entry['det_tclean']['utility']:.2f} / {a['utility']:.2f} / {b['utility']:.2f} "
                     f"| {entry.get('surprise_auroc_vs_clean', float('nan')):.2f} |")
    head = ("| corruption | dets | correct | det>=0.25 cov/prec | det>=t_clean cov/prec | SA-A cov/prec (conf@cov) "
            "| SA-B cov/prec (conf@cov) | ECE det/A/B | utility det_t/A/B | surprise AUROC |\n|" + "---|" * 10)
    md = f"relevance = {args.relevance}, t_clean = {t_clean:.3f}\n\n" + head + "\n" + "\n".join(table)
    print(md)
    out = args.out or args.rows_dir / f"robustness_{args.relevance}.json"
    out.write_text(json.dumps(res, indent=2))
    out.with_suffix(".md").write_text(md + "\n")


if __name__ == "__main__":
    main()
