"""Points-based scorecard: WoE features -> logistic regression -> points.

This is the model banks have used for decades because every applicant's score can be
read off a table: each feature contributes fixed points depending on which bin the
applicant falls into, and the points add up to the final score.

Points use the standard "points to double the odds" scaling, see scaling.py.
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from .scaling import pd_to_score, points_scaling  # noqa: F401  (re-exported)
from .woe import WoEBinner


def select_features(woe_train: pd.DataFrame, iv: pd.Series, iv_min: float, corr_max: float,
                    max_features: int) -> list:
    """Greedy selection: strongest IV first, skip anything too correlated with what is already in."""
    ranked = [f for f in iv.sort_values(ascending=False).index if iv[f] >= iv_min]
    corr = woe_train[ranked].corr().abs()
    selected: list = []
    for f in ranked:
        if all(corr.loc[f, s] <= corr_max for s in selected):
            selected.append(f)
        if len(selected) == max_features:
            break
    return selected


class Scorecard:
    def __init__(self, n_bins=10, min_bin_share=0.05, iv_min=0.02, corr_max=0.75, max_features=20,
                 C=0.1, pdo=20, base_score=600, base_odds=50):
        self.binner = WoEBinner(n_bins, min_bin_share)
        self.iv_min, self.corr_max, self.max_features, self.C = iv_min, corr_max, max_features, C
        self.pdo, self.base_score, self.base_odds = pdo, base_score, base_odds
        self.features: list = []
        self.coef: dict = {}
        self.intercept: float = 0.0

    def fit(self, X: pd.DataFrame, y) -> "Scorecard":
        self.binner.fit(X, y)
        woe = self.binner.transform(X)
        iv = self.binner.iv_table().set_index("feature")["iv"]
        self.iv = iv
        self.features = select_features(woe, iv, self.iv_min, self.corr_max, self.max_features)
        # A positive coefficient on WoE means "safer bin -> more risk", which is a collinearity
        # artefact a credit officer cannot defend. Drop the worst offender and refit until none is left.
        self.dropped_for_sign: list = []
        while True:
            lr = LogisticRegression(C=self.C, max_iter=2000)
            lr.fit(woe[self.features], np.asarray(y))
            coef = dict(zip(self.features, lr.coef_[0].astype(float)))
            wrong = {f: c for f, c in coef.items() if c > 0}
            if not wrong:
                break
            worst = max(wrong, key=wrong.get)
            self.features.remove(worst)
            self.dropped_for_sign.append(worst)
        self.coef = coef
        self.intercept = float(lr.intercept_[0])
        return self

    def _logit(self, X: pd.DataFrame) -> np.ndarray:
        woe = self.binner.transform(X, self.features)
        return self.intercept + woe.to_numpy() @ np.array([self.coef[f] for f in self.features])

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return 1 / (1 + np.exp(-self._logit(X)))

    def unexpected_signs(self) -> list:
        """WoE is oriented so higher = safer, so every coefficient should be negative
        (more WoE -> lower log-odds of default). A positive one usually means collinearity."""
        return [f for f, c in self.coef.items() if c > 0]

    def points_table(self) -> pd.DataFrame:
        factor, offset = points_scaling(self.pdo, self.base_score, self.base_odds)
        k = len(self.features)
        base_per_feature = (offset - factor * self.intercept) / k
        rows = []
        for f in self.features:
            fb = self.binner.bins[f]
            for row in fb.table:
                pts = base_per_feature - factor * self.coef[f] * row["woe"]
                rows.append({"feature": f, "bin": row["bin"], "n_train": row["n"],
                             "bad_rate": row["bad_rate"], "woe": row["woe"], "points": int(round(pts))})
        return pd.DataFrame(rows)

    def score(self, X: pd.DataFrame) -> np.ndarray:
        """Score in points (higher = safer). Equals pd_to_score(predict_proba(X)) up to rounding."""
        return pd_to_score(self.predict_proba(X), self.pdo, self.base_score, self.base_odds)

    def to_dict(self) -> dict:
        return {
            "features": self.features, "coef": self.coef, "intercept": self.intercept,
            "scaling": {"pdo": self.pdo, "base_score": self.base_score, "base_odds": self.base_odds},
            "binner": self.binner.to_dict(self.features),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Scorecard":
        obj = cls(**d["scaling"])
        obj.binner = WoEBinner.from_dict(d["binner"])
        obj.features, obj.coef, obj.intercept = d["features"], d["coef"], d["intercept"]
        return obj
