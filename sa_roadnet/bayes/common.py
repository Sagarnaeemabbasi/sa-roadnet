from __future__ import annotations

import numpy as np

try:  # pgmpy >= 1.0
    from pgmpy.models import DiscreteBayesianNetwork as BayesNet
except ImportError:  # older pgmpy
    from pgmpy.models import BayesianNetwork as BayesNet
from pgmpy.factors.discrete import TabularCPD
from pgmpy.inference import VariableElimination

__all__ = ["BayesNet", "TabularCPD", "VariableElimination", "ordinal_cpd", "query"]


def ordinal_cpd(score: float, n_states: int, centres: list[float], width: float = 0.55) -> np.ndarray:
    """Probability over ordered states (Low..High) concentrated around a numeric score.

    Used to turn compact domain-knowledge scores into full CPT columns.
    """
    c = np.asarray(centres, dtype=float)
    logits = -((score - c) ** 2) / (2 * width ** 2)
    p = np.exp(logits - logits.max())
    return p / p.sum()


def query(infer: VariableElimination, var: str, evidence: dict) -> dict[str, float]:
    f = infer.query([var], evidence=evidence, show_progress=False)
    names = f.state_names[var]
    return {s: float(v) for s, v in zip(names, f.values)}
