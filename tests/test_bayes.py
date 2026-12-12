import numpy as np

from sa_roadnet.bayes.priority import PriorityBN
from sa_roadnet.bayes.self_assessment import SelfAssessmentBN
from sa_roadnet.config import load_config

CFG = load_config()

GOOD = {"Lighting": "Good", "Blur": "Sharp", "Motion": "Low", "Surprise": "Low",
        "Confidence": "High", "Entropy": "Low", "Relevance": "OnTarget"}
BAD = {"Lighting": "Poor", "Blur": "Blurry", "Motion": "High", "Surprise": "High",
       "Confidence": "Low", "Entropy": "High", "Relevance": "OffTarget"}


def test_clear_evidence_is_reported():
    assert SelfAssessmentBN(CFG).decide(GOOD)["action"] == "Report"


def test_bad_evidence_is_not_reported():
    assert SelfAssessmentBN(CFG).decide(BAD)["action"] in ("Defer", "Recheck")


def test_ambiguous_evidence_triggers_epistemic_recheck():
    ev = {"Lighting": "Good", "Blur": "Sharp", "Confidence": "Medium", "Entropy": "High"}
    bn = SelfAssessmentBN(CFG)
    assert bn.decide(ev)["action"] == "Recheck"
    assert bn.decide({**ev, "Confirmation": "Confirmed"})["action"] == "Report"
    assert bn.decide({**ev, "Confirmation": "NotConfirmed"})["action"] == "Defer"


def test_reliability_monotone_in_confidence():
    bn = SelfAssessmentBN(CFG)
    s = [bn.decide({"Confidence": c})["reliability_score"] for c in ("Low", "Medium", "High")]
    assert s[0] < s[1] < s[2]


def test_poor_conditions_lower_reliability():
    bn = SelfAssessmentBN(CFG)
    good = bn.decide({"Confidence": "Medium", "Lighting": "Good", "Blur": "Sharp"})["reliability_score"]
    poor = bn.decide({"Confidence": "Medium", "Lighting": "Poor", "Blur": "Blurry"})["reliability_score"]
    assert poor < good


def test_ablation_drops_signals():
    cfg = {**CFG, "decision": {**CFG["decision"], "ablate": ["proto_self"]}}
    used = SelfAssessmentBN(cfg).decide(GOOD)["evidence_used"]
    assert "Lighting" not in used and "Confidence" in used


def test_review_update_keeps_valid_cpts(tmp_path):
    bn = SelfAssessmentBN(CFG)
    recs = [{"correct": False, "evidence": {"Confidence": "High", "Entropy": "Low"}}] * 30
    before = bn.decide({"Confidence": "High"})["reliability_score"]
    bn.update_from_reviews(recs)
    after = bn.decide({"Confidence": "High"})["reliability_score"]
    assert after < before                       # learned that high confidence was often wrong
    for v in bn.cpts.values():
        assert np.allclose(v.sum(axis=0), 1)
    bn.save(tmp_path / "cpts.json")
    assert SelfAssessmentBN.load(CFG, tmp_path / "cpts.json").decide({"Confidence": "High"})["reliability_score"] == after


def test_priority_ordering():
    bn = PriorityBN(CFG)
    hi = bn.assess(bn.evidence("D40", 0.08, 5, "Main"))
    lo = bn.assess(bn.evidence("D00", 0.002, 1, "Street"))
    assert hi["priority"] == "High" and lo["priority"] == "Low"
    assert hi["priority_score"] > lo["priority_score"]


def test_priority_unknown_road_class():
    bn = PriorityBN(CFG)
    r = bn.assess(bn.evidence("D20", 0.03, 2, "Unknown"))
    assert "RoadClass" not in r["evidence_used"] and r["priority"] in ("Low", "Medium", "High")


def test_em_neutralises_uninformative_signal_and_keeps_informative_one():
    rng = np.random.default_rng(0)
    recs = []
    for _ in range(3000):
        correct = rng.random() < 0.6
        conf = ("VeryHigh" if rng.random() < 0.7 else "Low") if correct else ("VeryHigh" if rng.random() < 0.2 else "Low")
        light = "Good" if rng.random() < 0.5 else "Poor"            # independent of correctness
        recs.append({"correct": bool(correct), "evidence": {"Confidence": conf, "Lighting": light}})
    bn = SelfAssessmentBN(CFG)
    prior_gap = bn.decide({"Lighting": "Good"})["reliability_score"] - bn.decide({"Lighting": "Poor"})["reliability_score"]
    trace = bn.fit_em(recs)
    assert trace[-1] >= trace[0]                                     # EM increases likelihood
    gap = bn.decide({"Lighting": "Good"})["reliability_score"] - bn.decide({"Lighting": "Poor"})["reliability_score"]
    assert abs(gap) < 0.4 * prior_gap                                # hand-set effect mostly removed (latent IQ limits EM)
    hi = bn.decide({"Confidence": "VeryHigh"})["reliability_score"]
    lo = bn.decide({"Confidence": "Low"})["reliability_score"]
    assert abs(hi - 0.84) < 0.06 and abs(lo - 0.33) < 0.06           # true P(correct | conf) = 0.84 / 0.33
