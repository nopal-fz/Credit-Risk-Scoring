"""Ranking and calibration metrics used in credit risk."""
import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score, roc_curve


def ks_statistic(y, p) -> float:
    """Kolmogorov-Smirnov: largest gap between the cumulative score distributions of
    defaulters and non-defaulters. Banks often quote KS next to Gini."""
    fpr, tpr, _ = roc_curve(y, p)
    return float(np.max(tpr - fpr))


def binary_metrics(y, p) -> dict:
    y, p = np.asarray(y), np.asarray(p)
    auc = roc_auc_score(y, p)
    top = p >= np.quantile(p, 0.9)
    return {
        "auc": float(auc),
        "gini": float(2 * auc - 1),
        "ks": ks_statistic(y, p),
        "brier": float(brier_score_loss(y, p)),
        "log_loss": float(log_loss(y, np.clip(p, 1e-6, 1 - 1e-6))),
        "mean_pd": float(p.mean()),
        "default_rate": float(y.mean()),
        # share of all defaulters caught in the riskiest 10% of applicants
        "capture_top10": float(y[top].sum() / y.sum()),
    }


def calibration_table(y, p, n_bins: int = 10) -> pd.DataFrame:
    """Applicants sorted into deciles of predicted PD; a calibrated model has
    mean_pd close to observed_rate in every row."""
    df = pd.DataFrame({"y": np.asarray(y), "p": np.asarray(p)})
    df["decile"] = pd.qcut(df["p"].rank(method="first"), n_bins, labels=False) + 1
    out = df.groupby("decile").agg(n=("y", "size"), mean_pd=("p", "mean"), observed_rate=("y", "mean"))
    return out.reset_index()
