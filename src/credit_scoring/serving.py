"""Load the trained LightGBM model and score applicants with reasons."""
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from .gbm import contributions, to_model_frame
from .scaling import pd_to_score

# plain-language names for the features that most often show up as reasons
READABLE = {
    "EXT_SOURCE_1": "External credit score 1", "EXT_SOURCE_2": "External credit score 2",
    "EXT_SOURCE_3": "External credit score 3", "EXT_SOURCE_MEAN": "Average external credit score",
    "EXT_SOURCE_MIN": "Lowest external credit score", "PAYMENT_RATE": "Annuity as share of loan",
    "CREDIT_TO_GOODS": "Loan amount vs goods price", "AGE_YEARS": "Age", "DAYS_BIRTH": "Age (days)",
    "DAYS_EMPLOYED": "Employment length", "ANNUITY_TO_INCOME": "Annuity as share of income",
    "CREDIT_TO_INCOME": "Loan amount vs income", "INST_LATE_SHARE": "Share of late installments",
    "INST_DAYS_LATE_MEAN": "Average days late on installments", "PREV_REFUSED_SHARE": "Share of earlier applications refused",
    "BUR_ACTIVE_DEBT_SUM": "Active debt at other lenders", "BUR_DAYS_CREDIT_MAX": "Days since newest bureau loan",
    "CC_UTILIZATION_MEAN": "Average credit card utilization", "NAME_EDUCATION_TYPE": "Education",
    "CODE_GENDER": "Gender", "ORGANIZATION_TYPE": "Employer type", "OCCUPATION_TYPE": "Occupation",
}


class Scorer:
    def __init__(self, model_dir: str | Path):
        model_dir = Path(model_dir)
        self.meta = json.loads((model_dir / "meta.json").read_text(encoding="utf-8"))
        self.booster = lgb.Booster(model_file=str(model_dir / "lgbm.txt"))
        self.features = self.meta["features"]
        self.categories = self.meta["categories"]
        self.cutoff = self.meta["cutoff_pd"]
        self.scaling = self.meta["scaling"]
        sample = model_dir / "sample_applicants.parquet"
        self.sample = pd.read_parquet(sample).set_index("SK_ID_CURR") if sample.exists() else None

    def score_frame(self, X: pd.DataFrame, n_reasons: int = 5) -> list[dict]:
        frame = to_model_frame(X, self.features, self.categories)
        pd_hat = self.booster.predict(frame)
        contrib = contributions(self.booster, frame).drop(columns="_baseline")
        scores = pd_to_score(pd_hat, **self.scaling)
        out = []
        for i in range(len(frame)):
            row = contrib.iloc[i]
            top = row[row > 0].sort_values(ascending=False).head(n_reasons)
            reasons = []
            for feat, val in top.items():
                raw = frame.iloc[i][feat]
                reasons.append({
                    "feature": feat,
                    "label": READABLE.get(feat, feat),
                    "value": None if pd.isna(raw) else (raw if isinstance(raw, str) else float(raw)),
                    "impact": round(float(val), 4),
                })
            p = float(pd_hat[i])
            out.append({
                "probability_of_default": round(p, 4),
                "score": int(round(float(scores[i]))),
                "decision": "approve" if p <= self.cutoff else "refuse",
                "cutoff_pd": round(self.cutoff, 4),
                "risk_reasons": reasons,
            })
        return out

    def score_one(self, features: dict) -> dict:
        row = {k: (np.nan if v is None else v) for k, v in features.items()}
        return self.score_frame(pd.DataFrame([row]))[0]

    def sample_features(self, sk_id_curr: int) -> dict | None:
        if self.sample is None or sk_id_curr not in self.sample.index:
            return None
        row = self.sample.loc[sk_id_curr]
        return {k: (None if pd.isna(v) else (v.item() if hasattr(v, "item") else v)) for k, v in row.items()}
