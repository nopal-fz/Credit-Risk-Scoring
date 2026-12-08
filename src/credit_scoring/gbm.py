"""LightGBM challenger model and its per-applicant explanations."""
import lightgbm as lgb
import numpy as np
import pandas as pd


def to_model_frame(X: pd.DataFrame, features: list, categories: dict) -> pd.DataFrame:
    """Column order and categorical levels exactly as in training.
    Levels not seen in training become NaN, which LightGBM treats as missing."""
    X = X.reindex(columns=features).copy()
    for col, levels in categories.items():
        X[col] = pd.Categorical(X[col].astype(object), categories=levels)
    for col in X.columns:
        if col not in categories:
            X[col] = pd.to_numeric(X[col], errors="coerce").astype(float)
    return X


def infer_categories(X: pd.DataFrame) -> dict:
    cats = {}
    for col in X.columns:
        if not pd.api.types.is_numeric_dtype(X[col]):
            levels = sorted(str(v) for v in X[col].dropna().unique())
            cats[col] = levels
    return cats


def train_lgbm(X_train, y_train, X_valid, y_valid, params: dict, num_boost_round: int,
               early_stopping_rounds: int, seed: int) -> lgb.Booster:
    params = {**params, "seed": seed, "metric": "auc"}
    dtrain = lgb.Dataset(X_train, label=np.asarray(y_train), categorical_feature="auto", free_raw_data=False)
    dvalid = lgb.Dataset(X_valid, label=np.asarray(y_valid), reference=dtrain)
    return lgb.train(
        params, dtrain, num_boost_round=num_boost_round, valid_sets=[dvalid], valid_names=["valid"],
        callbacks=[lgb.early_stopping(early_stopping_rounds, verbose=False), lgb.log_evaluation(200)],
    )


def contributions(booster: lgb.Booster, X: pd.DataFrame) -> pd.DataFrame:
    """SHAP values computed by LightGBM itself (TreeSHAP), in log-odds of default.
    Positive = pushes this applicant towards default. The last column is the baseline;
    baseline + row sum = the model's log-odds for that applicant."""
    contrib = booster.predict(X, pred_contrib=True, num_iteration=booster.best_iteration)
    return pd.DataFrame(contrib, columns=[*X.columns, "_baseline"], index=X.index)
