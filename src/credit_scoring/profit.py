"""Turn a PD model into an approve/refuse rule by expected profit, not by AUC.

Unit economics (deliberately simple, all as fractions of the loan amount):
    repaid loan     -> +margin * AMT_CREDIT
    defaulted loan  -> -lgd * AMT_CREDIT
Approving an applicant with default probability p is worth it while
    (1 - p) * margin - p * lgd > 0   <=>   p < margin / (margin + lgd)
That break-even PD only holds if the model's probabilities are calibrated, so we also
pick the cutoff empirically on the validation set and compare the two.
"""
import numpy as np
import pandas as pd


def breakeven_pd(margin: float, lgd: float) -> float:
    return margin / (margin + lgd)


def realized_profit(y, credit, margin: float, lgd: float) -> np.ndarray:
    y, credit = np.asarray(y), np.asarray(credit, dtype=float)
    return np.where(y == 0, margin * credit, -lgd * credit)


def evaluate_cutoff(y, pd_hat, credit, cutoff: float, margin: float, lgd: float) -> dict:
    y, pd_hat = np.asarray(y), np.asarray(pd_hat)
    approve = pd_hat <= cutoff
    profit = realized_profit(y, credit, margin, lgd)
    n = len(y)
    return {
        "cutoff_pd": float(cutoff),
        "approval_rate": float(approve.mean()),
        "bad_rate_approved": float(y[approve].mean()) if approve.any() else float("nan"),
        "bad_rate_refused": float(y[~approve].mean()) if (~approve).any() else float("nan"),
        "profit": float(profit[approve].sum()),
        "profit_per_applicant": float(profit[approve].sum() / n),
        "profit_approve_all": float(profit.sum()),
    }


def best_cutoff(y, pd_hat, credit, margin: float, lgd: float) -> float:
    """Approve applicants from the lowest PD upwards; return the PD at which
    cumulative realized profit peaks."""
    order = np.argsort(pd_hat, kind="stable")
    cum = np.cumsum(realized_profit(np.asarray(y)[order], np.asarray(credit)[order], margin, lgd))
    k = int(np.argmax(cum))
    return float(np.asarray(pd_hat)[order][k])


def cutoff_curve(y, pd_hat, credit, margin: float, lgd: float, steps: int = 40) -> pd.DataFrame:
    """Profit and bad rate for approval rates from 2.5% to 100%."""
    order = np.argsort(pd_hat, kind="stable")
    y_s = np.asarray(y)[order]
    profit_s = realized_profit(y_s, np.asarray(credit)[order], margin, lgd)
    n = len(y_s)
    rows = []
    for rate in np.linspace(1 / steps, 1, steps):
        k = max(int(round(rate * n)), 1)
        rows.append({
            "approval_rate": k / n,
            "cutoff_pd": float(np.asarray(pd_hat)[order][k - 1]),
            "bad_rate_approved": float(y_s[:k].mean()),
            "profit_per_applicant": float(profit_s[:k].sum() / n),
        })
    return pd.DataFrame(rows)
