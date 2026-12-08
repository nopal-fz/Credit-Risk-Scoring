"""Points scaling shared by the scorecard and the API (kept free of sklearn so the API image stays small).

    factor = pdo / ln(2)
    offset = base_score - factor * ln(base_odds)
    score  = offset + factor * ln(odds of being good)
With pdo=20, base_score=600, base_odds=50: 600 means 50:1 good:bad odds, 620 means 100:1, 580 means 25:1.
"""
import numpy as np


def points_scaling(pdo: float, base_score: float, base_odds: float) -> tuple[float, float]:
    factor = pdo / np.log(2)
    offset = base_score - factor * np.log(base_odds)
    return factor, offset


def pd_to_score(pd_bad, pdo: float, base_score: float, base_odds: float):
    """Map a probability of default onto the scorecard's points scale."""
    factor, offset = points_scaling(pdo, base_score, base_odds)
    p = np.clip(np.asarray(pd_bad, dtype=float), 1e-6, 1 - 1e-6)
    return offset + factor * np.log((1 - p) / p)
