"""Write reports/report.md and the figures from a finished training run."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.ticker import FuncFormatter, MaxNLocator  # noqa: E402
from sklearn.metrics import roc_curve  # noqa: E402

# reference palette (light surface): slot 1 blue, slot 2 orange; neutral inks for text and guides
COLORS = {"lightgbm": "#257de0", "scorecard": "#f47230"}
LABELS = {"lightgbm": "LightGBM", "scorecard": "WoE scorecard"}
INK, INK_2, GRID = "#191919", "#666666", "#e6e6e6"


def _style(ax, xlabel, ylabel):
    ax.set_xlabel(xlabel, color=INK_2)
    ax.set_ylabel(ylabel, color=INK_2)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK_2)


def _save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


def plot_roc(y, preds: dict, path):
    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    ax.plot([0, 1], [0, 1], color=INK_2, linewidth=1, linestyle=":")
    for name, p in preds.items():
        fpr, tpr, _ = roc_curve(y, p)
        ax.plot(fpr, tpr, color=COLORS[name], linewidth=2, label=LABELS[name])
    ax.legend(frameon=False, loc="lower right", labelcolor=INK)
    ax.set_title("ROC curve, test set", color=INK, loc="left")
    _style(ax, "False positive rate", "True positive rate")
    _save(fig, path)


def plot_calibration(tables: dict, path):
    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    hi = max(max(t["mean_pd"].max(), t["observed_rate"].max()) for t in tables.values()) * 1.05
    ax.plot([0, hi], [0, hi], color=INK_2, linewidth=1, linestyle=":")
    for name, t in tables.items():
        ax.plot(t["mean_pd"], t["observed_rate"], color=COLORS[name], linewidth=2, marker="o",
                markersize=5, markeredgecolor="white", label=LABELS[name])
    ax.legend(frameon=False, loc="upper left", labelcolor=INK)
    ax.set_title("Calibration by decile, test set", color=INK, loc="left")
    _style(ax, "Mean predicted PD", "Observed default rate")
    _save(fig, path)


def plot_profit(curves: dict, chosen: dict, path):
    fig, ax = plt.subplots(figsize=(6.2, 4.4))
    for name, c in curves.items():
        ax.plot(c["approval_rate"] * 100, c["profit_per_applicant"], color=COLORS[name], linewidth=2,
                label=LABELS[name])
        x, yv = chosen[name]["approval_rate"] * 100, chosen[name]["profit_per_applicant"]
        ax.plot([x], [yv], marker="o", markersize=8, color=COLORS[name], markeredgecolor="white",
                markeredgewidth=2)
    ax.axhline(0, color=INK_2, linewidth=1)
    ax.legend(frameon=False, loc="lower left", labelcolor=INK)
    ax.set_title("Profit per applicant vs approval rate, test set (dot = chosen cutoff)", color=INK,
                 loc="left", fontsize=10)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
    _style(ax, "Approval rate (%)", "Profit per applicant")
    _save(fig, path)


def plot_importance(importance: pd.Series, path, top: int = 15):
    imp = importance.head(top)[::-1]
    fig, ax = plt.subplots(figsize=(6.2, 0.32 * len(imp) + 1.0))
    ax.barh(imp.index, imp.values, color=COLORS["lightgbm"], height=0.6)
    ax.set_title(f"Top {len(imp)} LightGBM features, mean |SHAP| on test", color=INK, loc="left")
    _style(ax, "Mean |SHAP| (log-odds)", "")
    ax.grid(axis="y", visible=False)
    ax.xaxis.set_major_locator(MaxNLocator(5))
    _save(fig, path)


def pct(v) -> str:
    return "" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.1%}"


def money(v) -> str:
    return f"{v:,.0f}"


def _formatted(df: pd.DataFrame, pct_cols=(), money_cols=()) -> pd.DataFrame:
    df = df.copy()
    for c in pct_cols:
        df[c] = df[c].map(pct)
    for c in money_cols:
        df[c] = df[c].map(money)
    return df


def _fmt_table(df: pd.DataFrame, floatfmt: str = ".3f") -> str:
    def cell(v):
        if isinstance(v, (float, np.floating)):
            return "" if np.isnan(v) else format(v, floatfmt)
        return str(v)
    head = "| " + " | ".join(df.columns) + " |"
    sep = "| " + " | ".join("---" for _ in df.columns) + " |"
    rows = ["| " + " | ".join(cell(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join([head, sep, *rows])


def write_report(r: dict, report_dir: Path) -> Path:
    fig_dir = report_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    plot_roc(r["y_test"], r["pred_test"], fig_dir / "roc.png")
    plot_calibration(r["calibration"], fig_dir / "calibration.png")
    plot_profit(r["profit_curves"], r["cutoff_test"], fig_dir / "profit.png")
    plot_importance(r["importance"], fig_dir / "importance.png")

    m = r["metrics"]
    comp = pd.DataFrame([
        {"model": LABELS[name], "AUC": m[name]["test"]["auc"], "Gini": m[name]["test"]["gini"],
         "KS": m[name]["test"]["ks"], "Brier": m[name]["test"]["brier"],
         "Defaults caught in riskiest 10%": pct(m[name]["test"]["capture_top10"]),
         "AUC (valid)": m[name]["valid"]["auc"]}
        for name in ("scorecard", "lightgbm")
    ])

    ct = r["cutoff_test"]
    approve_all = ct["lightgbm"]["profit_approve_all"] / r["n_test"]
    profit_rows = [{"rule": "Approve everyone", "cutoff PD": float("nan"), "approval rate": 1.0,
                    "bad rate approved": m["lightgbm"]["test"]["default_rate"],
                    "profit / applicant": approve_all}]
    for name in ("scorecard", "lightgbm"):
        profit_rows.append({"rule": f"{LABELS[name]}, cutoff picked on valid", "cutoff PD": ct[name]["cutoff_pd"],
                            "approval rate": ct[name]["approval_rate"],
                            "bad rate approved": ct[name]["bad_rate_approved"],
                            "profit / applicant": ct[name]["profit_per_applicant"]})
    be = r["breakeven_test"]
    profit_rows.append({"rule": "LightGBM, break-even PD rule", "cutoff PD": be["cutoff_pd"],
                        "approval rate": be["approval_rate"], "bad rate approved": be["bad_rate_approved"],
                        "profit / applicant": be["profit_per_applicant"]})
    profit_df = _formatted(pd.DataFrame(profit_rows), ["approval rate", "bad rate approved"],
                           ["profit / applicant"])

    sens = _formatted(pd.DataFrame(r["sensitivity"]), ["margin", "lgd", "approval rate", "bad rate approved"],
                      ["profit / applicant", "approve-all profit / applicant"])
    calib = r["calibration"]["lightgbm"].rename(columns={"mean_pd": "mean predicted PD",
                                                         "observed_rate": "observed default rate"})
    fair = _formatted(pd.DataFrame(r["fairness"]), ["default rate", "approval rate", "bad rate approved"])
    sc = pd.DataFrame(r["scorecard_features"])
    imp = r["importance"].head(15).rename("mean abs SHAP").reset_index().rename(columns={"index": "feature"})

    cfg = r["config"]["profit"]
    lines = [
        "# Training report",
        "",
        f"Generated by `python -m credit_scoring.train` (commit `{r['git_sha']}`). "
        "All numbers below are on the held-out **test** set unless stated otherwise.",
        "",
        "## Data",
        "",
        f"- Applicants: {r['n_rows']:,} (train {r['n_train']:,} / valid {r['n_valid']:,} / test {r['n_test']:,}), "
        f"stratified split, seed {r['config']['seed']}",
        f"- Default rate: {m['lightgbm']['test']['default_rate']:.2%}",
        f"- Features from SQL: {r['n_features']} (excluded from both models: "
        f"{', '.join(r['config']['exclude_features'])})",
        f"- LightGBM stopped at {r['best_iteration']} trees (early stopping on valid AUC)",
        "",
        "## Model comparison",
        "",
        _fmt_table(comp),
        "",
        "![ROC](figures/roc.png)",
        "",
        "## From PD to a decision",
        "",
        f"Unit economics: a repaid loan earns {cfg['margin']:.0%} of `AMT_CREDIT`, a default loses "
        f"{cfg['lgd']:.0%}. Break-even PD = {r['breakeven_pd']:.3f}. "
        "The cutoff is chosen on the validation set and applied once to test.",
        "",
        _fmt_table(profit_df),
        "",
        "![Profit](figures/profit.png)",
        "",
        "### Sensitivity of the LightGBM cutoff to the assumptions",
        "",
        "Each row re-picks the cutoff on valid under different economics and reports test results.",
        "",
        _fmt_table(sens),
        "",
        "## Calibration (LightGBM)",
        "",
        _fmt_table(calib, ".4f"),
        "",
        "![Calibration](figures/calibration.png)",
        "",
        "## Approval rates by gender (LightGBM cutoff)",
        "",
        "`CODE_GENDER` is not a model input; this table only audits the outcome.",
        "",
        _fmt_table(fair),
        "",
        "## Scorecard",
        "",
        f"{len(sc)} features selected by IV (>= {r['config']['scorecard']['iv_min']}) with WoE correlation "
        f"<= {r['config']['scorecard']['corr_max']}. Full points table: `reports/scorecard_points.csv`.",
        "",
        _fmt_table(sc, ".4f"),
        "",
        ("Dropped after fitting because their coefficient came out positive (a safer bin would add risk, "
         "a collinearity artefact): " + ", ".join(f"`{f}`" for f in r["dropped_for_sign"]) + ". "
         "Every remaining coefficient is negative.")
        if r["dropped_for_sign"] else "Every coefficient has the expected (negative) sign.",
        "",
        "## What drives LightGBM",
        "",
        _fmt_table(imp, ".4f"),
        "",
        "![Importance](figures/importance.png)",
        "",
    ]
    path = report_dir / "report.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path
