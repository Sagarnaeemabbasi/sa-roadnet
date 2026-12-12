"""Self-assessment Bayesian Network (Haykin's executive, Friston's active inference).

Structure (latent nodes in brackets)::

    [ImageQuality] -> Lighting, Blur, Motion            (proto-self evidence)
    [Familiarity]  -> Surprise                           (free-energy proxy)
    [ImageQuality], [Familiarity] -> [Reliability]       (core self)
    [Reliability]  -> Confidence, Entropy, Relevance,    (perceptor + analyzer evidence)
                      Confirmation,                      (only observed after Re-check)
                      Correct                            (ground truth; observed only in training/reviews)

Reliability = latent belief about the detection's trustworthiness. ``Correct`` anchors
its meaning (its CPT is fixed), so ``reliability_score`` = P(Correct = Yes | evidence)
is a calibrated probability. All other CPTs start from domain knowledge and are
refined from labelled detections with EM (Dirichlet priors), so signals that carry
no information on the data become neutral instead of being forced in by hand.

The action is chosen by maximum expected utility over P(Reliability | evidence).
Re-check is an epistemic action: it gathers the Confirmation observation and the
decision is taken again.
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from .common import BayesNet, TabularCPD, VariableElimination, query

STATES = {
    "ImageQuality": ["Good", "Poor"],
    "Familiarity": ["Familiar", "Novel"],
    "Reliability": ["High", "Medium", "Low"],
    "Lighting": ["Good", "Poor"],
    "Blur": ["Sharp", "Blurry"],
    "Motion": ["Low", "High"],
    "Surprise": ["Low", "High"],
    "Confidence": ["VeryHigh", "High", "Medium", "Low", "VeryLow"],
    "Entropy": ["Low", "High"],
    "Relevance": ["OnTarget", "OffTarget"],
    "Confirmation": ["Confirmed", "NotConfirmed"],
    "Correct": ["Yes", "No"],
}
PARENTS = {
    "ImageQuality": [], "Familiarity": [],
    "Lighting": ["ImageQuality"], "Blur": ["ImageQuality"], "Motion": ["ImageQuality"],
    "Surprise": ["Familiarity"],
    "Reliability": ["ImageQuality", "Familiarity"],
    "Confidence": ["Reliability"], "Entropy": ["Reliability"],
    "Relevance": ["Reliability"], "Confirmation": ["Reliability"],
    "Correct": ["Reliability"],
}
HIDDEN = ["ImageQuality", "Familiarity", "Reliability"]
FIXED = {"Correct"}                    # anchors the meaning of Reliability; never re-estimated
# Domain-knowledge CPTs. Rows = child states, columns = parent-state combinations
# (pgmpy order: last parent varies fastest).
PRIOR_CPTS = {
    "ImageQuality": [[0.8], [0.2]],
    "Familiarity": [[0.85], [0.15]],
    "Lighting": [[0.9, 0.4], [0.1, 0.6]],
    "Blur": [[0.9, 0.35], [0.1, 0.65]],
    "Motion": [[0.85, 0.4], [0.15, 0.6]],
    "Surprise": [[0.9, 0.3], [0.1, 0.7]],
    #               Good/Fam Good/Nov Poor/Fam Poor/Nov
    "Reliability": [[0.70, 0.35, 0.30, 0.10],
                    [0.20, 0.35, 0.40, 0.30],
                    [0.10, 0.30, 0.30, 0.60]],
    #              R=High R=Med R=Low
    "Confidence": [[0.35, 0.10, 0.03],
                   [0.30, 0.20, 0.07],
                   [0.20, 0.30, 0.20],
                   [0.10, 0.25, 0.30],
                   [0.05, 0.15, 0.40]],
    "Entropy": [[0.80, 0.50, 0.20], [0.20, 0.50, 0.80]],
    "Relevance": [[0.80, 0.60, 0.35], [0.20, 0.40, 0.65]],
    "Confirmation": [[0.85, 0.55, 0.15], [0.15, 0.45, 0.85]],
    "Correct": [[0.95, 0.55, 0.10], [0.05, 0.45, 0.90]],
}
ACTIONS = ["Report", "Recheck", "Defer"]
SIGNAL_GROUPS = {   # used for ablation studies
    "proto_self": ["Lighting", "Blur", "Motion"],
    "entropy": ["Entropy"],
    "surprise": ["Surprise"],
    "analyzer": ["Relevance"],
    "confidence": ["Confidence"],
}


class SelfAssessmentBN:
    def __init__(self, cfg: dict, cpts: dict | None = None):
        self.cfg = cfg
        self.utilities = cfg["decision"]["utilities"]
        self.ablate = set(cfg["decision"].get("ablate") or [])
        self.cpts = {k: np.asarray(v, dtype=float) for k, v in PRIOR_CPTS.items()}
        for k, v in (cpts or {}).items():          # learned CPTs; skip stale shapes / unknown nodes
            v = np.asarray(v, dtype=float)
            if k in self.cpts and k not in FIXED and v.shape == self.cpts[k].shape:
                self.cpts[k] = v
        self._build()

    def _build(self) -> None:
        edges = [(p, c) for c, ps in PARENTS.items() for p in ps]
        self.model = BayesNet(edges)
        for node, parents in PARENTS.items():
            self.model.add_cpds(TabularCPD(
                node, len(STATES[node]), self.cpts[node],
                evidence=parents or None,
                evidence_card=[len(STATES[p]) for p in parents] or None,
                state_names={n: STATES[n] for n in [node] + parents}))
        assert self.model.check_model()
        self.infer = VariableElimination(self.model)
        self._cache: dict = {}

    # ------------------------------------------------------------- inference
    def _filter(self, evidence: dict) -> dict:
        drop = {n for g in self.ablate for n in SIGNAL_GROUPS.get(g, [])} | {"Correct"}
        return {k: v for k, v in evidence.items()
                if k in STATES and k not in drop and v is not None and v in STATES[k]}

    def posteriors(self, evidence: dict) -> tuple[dict[str, float], float]:
        """P(Reliability | e) and P(Correct = Yes | e), cached per evidence pattern."""
        ev = self._filter(evidence)
        key = tuple(sorted(ev.items()))
        if key not in self._cache:
            self._cache[key] = (query(self.infer, "Reliability", ev),
                                query(self.infer, "Correct", ev)["Yes"])
        return self._cache[key]

    def reliability(self, evidence: dict) -> dict[str, float]:
        return self.posteriors(evidence)[0]

    def decide(self, evidence: dict, rechecks_done: int = 0) -> dict:
        post, p_correct = self.posteriors(evidence)
        allowed = list(ACTIONS)
        if rechecks_done >= self.cfg["decision"]["max_rechecks"] or "Confirmation" in evidence:
            allowed.remove("Recheck")
        eu = {a: sum(post[r] * self.utilities[a][r] for r in post) for a in allowed}
        action = max(eu, key=eu.get)
        return {
            "action": action,
            "reliability": post,
            "reliability_score": p_correct,
            "expected_utility": eu,
            "evidence_used": self._filter(evidence),
        }

    # -------------------------------------------------------------- learning
    def fit_em(self, records: list[dict], ess: float = 10.0, iters: int = 30, tol: float = 1e-4) -> list[float]:
        """Refine all non-fixed CPTs from labelled detections with EM.

        ``records``: [{"evidence": {...discretised signals...}, "correct": bool}, ...].
        Hidden nodes: ImageQuality, Familiarity, Reliability. The Dirichlet prior is
        the current CPT times ``ess`` (equivalent sample size), which keeps the
        domain knowledge where the data say little. Returns the log-likelihood trace.
        """
        prior = {k: v.copy() for k, v in self.cpts.items()}
        patterns: dict[tuple, int] = defaultdict(int)       # identical evidence -> one E-step
        for r in records:
            ev = self._filter(r.get("evidence", {}))
            ev["Correct"] = "Yes" if r["correct"] else "No"
            patterns[tuple(sorted(ev.items()))] += 1
        trace = []
        for _ in range(iters):
            counts = {k: np.zeros_like(v) for k, v in self.cpts.items()}
            ll = 0.0
            for key, n in patterns.items():
                joint = self._joint_hidden(dict(key))                    # unnormalised (IQ, F, R)
                pe = joint.sum()
                ll += n * np.log(max(pe, 1e-300))
                joint = joint / pe
                p_iq, p_f, p_r = joint.sum((1, 2)), joint.sum((0, 2)), joint.sum((0, 1))
                counts["ImageQuality"][:, 0] += n * p_iq
                counts["Familiarity"][:, 0] += n * p_f
                counts["Reliability"] += n * joint.reshape(4, 3).T          # col = iq*2 + f
                for node, val in key:
                    s_ = STATES[node].index(val)
                    par = PARENTS[node]
                    if par == ["ImageQuality"]:
                        counts[node][s_] += n * p_iq
                    elif par == ["Familiarity"]:
                        counts[node][s_] += n * p_f
                    elif par == ["Reliability"]:
                        counts[node][s_] += n * p_r
            for k in self.cpts:
                if k in FIXED:
                    continue
                post = prior[k] * ess + counts[k]
                self.cpts[k] = post / post.sum(axis=0, keepdims=True)
            self._build()
            trace.append(ll)
            if len(trace) > 1 and abs(trace[-1] - trace[-2]) < tol * abs(trace[-2]):
                break
        return trace

    def _joint_hidden(self, ev: dict) -> np.ndarray:
        """Exact P(IQ, F, R, evidence) by enumeration (2 x 2 x 3 hidden states)."""
        c = self.cpts
        j = (c["ImageQuality"][:, 0][:, None, None] * c["Familiarity"][:, 0][None, :, None]
             * c["Reliability"].T.reshape(2, 2, 3))
        for node, val in ev.items():
            row = c[node][STATES[node].index(val)]
            par = PARENTS[node]
            if par == ["ImageQuality"]:
                j = j * row[:, None, None]
            elif par == ["Familiarity"]:
                j = j * row[None, :, None]
            elif par == ["Reliability"]:
                j = j * row[None, None, :]
        return j

    def update_from_reviews(self, records: list[dict], ess: float = 10.0) -> None:
        """Reviewer verdicts are labelled detections: refine the CPTs with EM.
        This closes Haykin's perception-action cycle (feedback -> self-model)."""
        if records:
            self.fit_em(records, ess=ess)

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps({k: v.tolist() for k, v in self.cpts.items()}, indent=1))

    @classmethod
    def load(cls, cfg: dict, path: str | Path) -> "SelfAssessmentBN":
        p = Path(path)
        cpts = json.loads(p.read_text()) if p.exists() else None
        return cls(cfg, cpts)


def confidence_state(conf: float, cfg: dict) -> str:
    """Five confidence bins; thresholds (descending) come from ``decision.conf_bins``."""
    bins = cfg["decision"].get("conf_bins") or [0.6, 0.45, 0.3, 0.2]
    for thr, name in zip(bins, STATES["Confidence"]):
        if conf >= thr:
            return name
    return STATES["Confidence"][-1]
