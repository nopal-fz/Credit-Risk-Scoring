"""Train both models, pick the cutoff, evaluate on test, save artifacts and the report.

    python -m credit_scoring.train --features data/features.parquet
"""
import argparse
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from .config import load_config
from .gbm import contributions, infer_categories, to_model_frame, train_lgbm
from .metrics import binary_metrics, calibration_table
from .profit import best_cutoff, breakeven_pd, cutoff_curve, evaluate_cutoff
from .report import write_report
from .scorecard import Scorecard

N_SAMPLE_APPLICANTS = 200
SHAP_ROWS = 20000


def split_indices(y: pd.Series, test_size: float, valid_size: float, seed: int):
    idx = np.arange(len(y))
    rest, test = train_test_split(idx, test_size=test_size, stratify=y, random_state=seed)
    train, valid = train_test_split(rest, test_size=valid_size / (1 - test_size), stratify=y.iloc[rest],
                                    random_state=seed)
    return train, valid, test


def run(features_path, model_dir="models", report_dir="reports", cfg: dict | None = None) -> dict:
    cfg = cfg or load_config()
    t0 = time.perf_counter()
    model_dir, report_dir = Path(model_dir), Path(report_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(features_path)
    y = df["TARGET"].astype(int)
    features = [c for c in df.columns if c not in cfg["exclude_features"]]
    X = df[features]
    credit = df["AMT_CREDIT"].to_numpy(dtype=float)

    i_tr, i_va, i_te = split_indices(y, cfg["split"]["test_size"], cfg["split"]["valid_size"], cfg["seed"])
    parts = {"train": i_tr, "valid": i_va, "test": i_te}
    print(f"rows {len(df):,}  features {len(features)}  default rate {y.mean():.4f}")

    # --- champion-challenger: scorecard vs LightGBM --------------------------------
    sc = Scorecard(**cfg["scorecard"]).fit(X.iloc[i_tr], y.iloc[i_tr])
    print(f"scorecard: {len(sc.features)} features selected")

    cats = infer_categories(X.iloc[i_tr])
    frame = {k: to_model_frame(X.iloc[v], features, cats) for k, v in parts.items()}
    lg = cfg["lightgbm"]
    booster = train_lgbm(frame["train"], y.iloc[i_tr], frame["valid"], y.iloc[i_va], lg["params"],
                         lg["num_boost_round"], lg["early_stopping_rounds"], cfg["seed"])
    print(f"lightgbm: best iteration {booster.best_iteration}")

    pred = {
        "scorecard": {k: sc.predict_proba(X.iloc[v]) for k, v in parts.items()},
        "lightgbm": {k: booster.predict(frame[k], num_iteration=booster.best_iteration) for k in parts},
    }
    metrics = {m: {k: binary_metrics(y.iloc[parts[k]], p) for k, p in by_split.items()}
               for m, by_split in pred.items()}
    for m in pred:
        print(f"{m:<10} test AUC {metrics[m]['test']['auc']:.4f}  KS {metrics[m]['test']['ks']:.4f}")

    # --- cutoff: pick on valid, report on test -------------------------------------
    margin, lgd = cfg["profit"]["margin"], cfg["profit"]["lgd"]
    y_va, y_te = y.iloc[i_va].to_numpy(), y.iloc[i_te].to_numpy()
    cutoff_test, profit_curves = {}, {}
    for m in pred:
        cut = best_cutoff(y_va, pred[m]["valid"], credit[i_va], margin, lgd)
        cutoff_test[m] = evaluate_cutoff(y_te, pred[m]["test"], credit[i_te], cut, margin, lgd)
        profit_curves[m] = cutoff_curve(y_te, pred[m]["test"], credit[i_te], margin, lgd)
    be = breakeven_pd(margin, lgd)
    breakeven_test = evaluate_cutoff(y_te, pred["lightgbm"]["test"], credit[i_te], be, margin, lgd)

    sensitivity = []
    for mg in cfg["profit"]["sensitivity"]["margin"]:
        for ld in cfg["profit"]["sensitivity"]["lgd"]:
            cut = best_cutoff(y_va, pred["lightgbm"]["valid"], credit[i_va], mg, ld)
            ev = evaluate_cutoff(y_te, pred["lightgbm"]["test"], credit[i_te], cut, mg, ld)
            sensitivity.append({"margin": mg, "lgd": ld, "break-even PD": breakeven_pd(mg, ld),
                                "cutoff PD (valid)": ev["cutoff_pd"], "approval rate": ev["approval_rate"],
                                "bad rate approved": ev["bad_rate_approved"],
                                "profit / applicant": ev["profit_per_applicant"],
                                "approve-all profit / applicant": ev["profit_approve_all"] / len(i_te)})

    # --- fairness audit on a column the model never saw -------------------------------
    fairness = []
    if "CODE_GENDER" in df.columns:
        gender = df["CODE_GENDER"].iloc[i_te].astype(object).fillna("missing").to_numpy()
        approve = pred["lightgbm"]["test"] <= cutoff_test["lightgbm"]["cutoff_pd"]
        for g in sorted(set(gender)):
            mask = gender == g
            if mask.sum() < 30:
                continue  # too few applicants to say anything (the data has a handful of "XNA")
            fairness.append({"group": g, "applicants": int(mask.sum()),
                             "default rate": float(y_te[mask].mean()),
                             "approval rate": float(approve[mask].mean()),
                             "bad rate approved": float(y_te[mask & approve].mean())})

    # --- explanations --------------------------------------------------------------
    shap_frame = frame["test"].iloc[:SHAP_ROWS]
    contrib = contributions(booster, shap_frame).drop(columns="_baseline")
    importance = contrib.abs().mean().sort_values(ascending=False)

    calibration = {m: calibration_table(y_te, pred[m]["test"]) for m in pred}
    iv = sc.iv
    scorecard_features = [{"feature": f, "iv": float(iv[f]), "coefficient": sc.coef[f],
                           "bins": len(sc.binner.bins[f].woe)} for f in sc.features]

    # --- artifacts -----------------------------------------------------------------
    git_sha = os.environ.get("GITHUB_SHA", "local")[:7]
    booster.save_model(str(model_dir / "lgbm.txt"), num_iteration=booster.best_iteration)
    (model_dir / "scorecard.json").write_text(json.dumps(sc.to_dict(), indent=1), encoding="utf-8")
    sc.points_table().to_csv(report_dir / "scorecard_points.csv", index=False)
    sc.iv.rename("iv").to_csv(report_dir / "iv_all_features.csv")
    sample = df.iloc[i_te[:N_SAMPLE_APPLICANTS]][["SK_ID_CURR", *features]]
    sample.to_parquet(model_dir / "sample_applicants.parquet", index=False)

    summary = {
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_sha": git_sha,
        "rows": {"total": len(df), **{k: len(v) for k, v in parts.items()}},
        "default_rate": float(y.mean()),
        "metrics": metrics,
        "cutoff": {"profit_margin": margin, "lgd": lgd, "breakeven_pd": be, "test": cutoff_test,
                   "breakeven_test": breakeven_test},
        "best_iteration": booster.best_iteration,
        "seconds": round(time.perf_counter() - t0, 1),
    }
    meta = {
        "features": features,
        "categories": cats,
        "cutoff_pd": cutoff_test["lightgbm"]["cutoff_pd"],
        "scaling": {k: cfg["scorecard"][k] for k in ("pdo", "base_score", "base_odds")},
        "test_auc": metrics["lightgbm"]["test"]["auc"],
        "trained_at": summary["trained_at"],
        "git_sha": git_sha,
    }
    (model_dir / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    (report_dir / "metrics.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")

    write_report({
        "config": cfg, "git_sha": git_sha, "n_rows": len(df), "n_train": len(i_tr), "n_valid": len(i_va),
        "n_test": len(i_te), "n_features": len(features), "best_iteration": booster.best_iteration,
        "metrics": metrics, "y_test": y_te, "pred_test": {m: pred[m]["test"] for m in pred},
        "cutoff_test": cutoff_test, "breakeven_pd": be, "breakeven_test": breakeven_test,
        "profit_curves": profit_curves, "sensitivity": sensitivity, "calibration": calibration,
        "fairness": fairness, "scorecard_features": scorecard_features,
        "unexpected_signs": sc.unexpected_signs(), "importance": importance,
    }, report_dir)
    print(f"done in {summary['seconds']}s -> {model_dir}/, {report_dir}/report.md")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="data/features.parquet")
    ap.add_argument("--models", default="models")
    ap.add_argument("--reports", default="reports")
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    run(args.features, args.models, args.reports, load_config(args.config))


if __name__ == "__main__":
    main()
