"""Scoring API.

    uvicorn api.main:app --reload            # then open http://127.0.0.1:8000/docs

POST /score               score an applicant from a feature dict (missing features are allowed)
GET  /applicants          list the sample applicant ids bundled with the model
GET  /applicants/{id}     score one of those sample applicants
"""
import os
from functools import lru_cache

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from credit_scoring.serving import Scorer

MODEL_DIR = os.environ.get("MODEL_DIR", "models")

app = FastAPI(title="Credit Risk Scoring", version="0.1.0",
              description="LightGBM PD model trained on Home Credit data, with a profit-based cutoff.")


@lru_cache(maxsize=1)
def get_scorer() -> Scorer:
    return Scorer(MODEL_DIR)


class ScoreRequest(BaseModel):
    features: dict[str, float | int | str | None] = Field(
        ..., examples=[{"EXT_SOURCE_2": 0.35, "EXT_SOURCE_3": 0.2, "AMT_CREDIT": 450000, "AMT_INCOME_TOTAL": 135000,
                        "AMT_ANNUITY": 24000, "DAYS_BIRTH": -12000, "NAME_EDUCATION_TYPE": "Higher education"}])


class Reason(BaseModel):
    feature: str
    label: str
    value: float | str | None
    impact: float = Field(description="SHAP contribution to log-odds of default; higher = riskier")


class ScoreResponse(BaseModel):
    probability_of_default: float
    score: int = Field(description="Points scale: 600 = 50:1 good:bad odds, +20 points doubles the odds")
    decision: str
    cutoff_pd: float
    risk_reasons: list[Reason]


@app.get("/health")
def health():
    s = get_scorer()
    return {"status": "ok", "model_trained_at": s.meta["trained_at"], "git_sha": s.meta["git_sha"],
            "test_auc": round(s.meta["test_auc"], 4), "n_features": len(s.features)}


@app.post("/score", response_model=ScoreResponse)
def score(req: ScoreRequest):
    s = get_scorer()
    unknown = sorted(set(req.features) - set(s.features))
    if unknown:
        raise HTTPException(422, f"unknown features: {unknown[:10]}")
    return s.score_one(req.features)


@app.get("/applicants")
def list_applicants(limit: int = 20):
    s = get_scorer()
    if s.sample is None:
        return []
    return [int(i) for i in s.sample.index[:limit]]


@app.get("/applicants/{sk_id_curr}", response_model=ScoreResponse)
def score_applicant(sk_id_curr: int):
    s = get_scorer()
    features = s.sample_features(sk_id_curr)
    if features is None:
        raise HTTPException(404, "applicant not in the bundled sample; see GET /applicants")
    return s.score_one(features)
