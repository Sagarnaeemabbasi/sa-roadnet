"""Repair-priority Bayesian Network.

    DamageType, Size              -> Severity
    Severity, RoadClass, Persistence -> RepairPriority

CPTs are generated from compact domain-knowledge scores (e.g. potholes are
more severe than hairline cracks; main roads are more urgent than streets) and
can be refined with reviewer-assigned priorities.
"""
from __future__ import annotations

import itertools

import numpy as np

from .common import BayesNet, TabularCPD, VariableElimination, ordinal_cpd, query

STATES = {
    "DamageType": ["D00", "D10", "D20", "D40"],
    "Size": ["Small", "Medium", "Large"],
    "Persistence": ["Low", "High"],
    "RoadClass": ["Main", "Secondary", "Street"],
    "Severity": ["Low", "Medium", "High"],
    "RepairPriority": ["Low", "Medium", "High"],
}
DAMAGE_LABELS = {"D00": "Longitudinal crack", "D10": "Transverse crack",
                 "D20": "Alligator crack", "D40": "Pothole"}
TYPE_SCORE = {"D00": 0.0, "D10": 0.3, "D20": 1.0, "D40": 1.6}
SIZE_SCORE = {"Small": 0.0, "Medium": 0.7, "Large": 1.4}
SEV_SCORE = {"Low": 0.0, "Medium": 1.2, "High": 2.4}
ROAD_SCORE = {"Main": 1.0, "Secondary": 0.5, "Street": 0.0}
PERSIST_SCORE = {"Low": 0.0, "High": 0.4}


def _severity_cpt() -> np.ndarray:
    cols = [ordinal_cpd(TYPE_SCORE[t] + SIZE_SCORE[s], 3, [0.0, 1.2, 2.4])
            for t, s in itertools.product(STATES["DamageType"], STATES["Size"])]
    return np.stack(cols, axis=1)


def _priority_cpt() -> np.ndarray:
    cols = [ordinal_cpd(SEV_SCORE[v] + ROAD_SCORE[r] + PERSIST_SCORE[p], 3, [0.4, 1.8, 3.2])
            for v, r, p in itertools.product(STATES["Severity"], STATES["RoadClass"], STATES["Persistence"])]
    return np.stack(cols, axis=1)


class PriorityBN:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        m = BayesNet([("DamageType", "Severity"), ("Size", "Severity"),
                      ("Severity", "RepairPriority"), ("RoadClass", "RepairPriority"),
                      ("Persistence", "RepairPriority")])
        sn = lambda *ns: {n: STATES[n] for n in ns}  # noqa: E731
        m.add_cpds(
            TabularCPD("DamageType", 4, [[0.35], [0.25], [0.2], [0.2]], state_names=sn("DamageType")),
            TabularCPD("Size", 3, [[0.5], [0.35], [0.15]], state_names=sn("Size")),
            TabularCPD("Persistence", 2, [[0.6], [0.4]], state_names=sn("Persistence")),
            TabularCPD("RoadClass", 3, [[0.25], [0.3], [0.45]], state_names=sn("RoadClass")),
            TabularCPD("Severity", 3, _severity_cpt(), evidence=["DamageType", "Size"],
                       evidence_card=[4, 3], state_names=sn("Severity", "DamageType", "Size")),
            TabularCPD("RepairPriority", 3, _priority_cpt(),
                       evidence=["Severity", "RoadClass", "Persistence"], evidence_card=[3, 3, 2],
                       state_names=sn("RepairPriority", "Severity", "RoadClass", "Persistence")),
        )
        assert m.check_model()
        self.model, self.infer = m, VariableElimination(m)

    def evidence(self, cls_name: str, box_area_frac: float, frames_seen: int,
                 road_class: str | None) -> dict:
        p = self.cfg["priority"]
        ev = {"Size": "Small" if box_area_frac < p["size_small"]
              else "Large" if box_area_frac >= p["size_large"] else "Medium",
              "Persistence": "High" if frames_seen >= p["persistence_high"] else "Low"}
        if cls_name in STATES["DamageType"]:
            ev["DamageType"] = cls_name
        if road_class in STATES["RoadClass"]:
            ev["RoadClass"] = road_class
        return ev

    def assess(self, evidence: dict) -> dict:
        sev = query(self.infer, "Severity", evidence)
        pri = query(self.infer, "RepairPriority", evidence)
        return {
            "severity": max(sev, key=sev.get), "severity_probs": sev,
            "priority": max(pri, key=pri.get), "priority_probs": pri,
            "priority_score": pri["High"] + 0.5 * pri["Medium"],
            "evidence_used": evidence,
        }
