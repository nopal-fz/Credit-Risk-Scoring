"""Generate a small synthetic dataset with the same files and columns as the Kaggle data.

Used by the tests and CI, so the whole pipeline can run without downloading 2.6 GB.
A hidden risk factor drives both the default label and the history tables, so a
working pipeline must find signal (AUC well above 0.5); a broken join would not.

    python -m credit_scoring.fixture --out data/fixture --n 3000
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def _sigmoid(x):
    return 1 / (1 + np.exp(-x))


def make_fixture(out_dir: str | Path, n: int = 3000, seed: int = 0) -> Path:
    rng = np.random.default_rng(seed)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    ids = np.arange(100001, 100001 + n)
    risk = rng.normal(size=n)  # hidden risk: higher = more likely to default
    target = rng.binomial(1, _sigmoid(-2.8 + 1.3 * risk))

    def maybe_nan(values, share):
        values = np.asarray(values, dtype=float)
        values[rng.random(len(values)) < share] = np.nan
        return values

    income = np.round(rng.lognormal(11.9, 0.5, n), -2)
    credit = np.round(income * rng.uniform(1, 6, n), -2)
    annuity = np.round(credit / rng.integers(12, 60, n) * 1.2, 1)
    days_employed = -rng.integers(100, 12000, n).astype(float)
    days_employed[rng.random(n) < 0.15] = 365243  # pensioners / unemployed placeholder

    app = pd.DataFrame({
        "SK_ID_CURR": ids,
        "TARGET": target,
        "NAME_CONTRACT_TYPE": rng.choice(["Cash loans", "Revolving loans"], n, p=[0.9, 0.1]),
        "CODE_GENDER": rng.choice(["F", "M", "XNA"], n, p=[0.65, 0.3499, 0.0001]),
        "FLAG_OWN_CAR": rng.choice(["Y", "N"], n),
        "FLAG_OWN_REALTY": rng.choice(["Y", "N"], n),
        "CNT_CHILDREN": rng.poisson(0.4, n),
        "AMT_INCOME_TOTAL": income,
        "AMT_CREDIT": credit,
        "AMT_ANNUITY": annuity,
        "AMT_GOODS_PRICE": np.round(credit * rng.uniform(0.8, 1.0, n), -2),
        "NAME_INCOME_TYPE": rng.choice(["Working", "Commercial associate", "Pensioner", "State servant"], n),
        "NAME_EDUCATION_TYPE": rng.choice(
            ["Secondary / secondary special", "Higher education", "Incomplete higher", "Lower secondary"], n,
            p=[0.7, 0.24, 0.04, 0.02]),
        "NAME_FAMILY_STATUS": rng.choice(["Married", "Single / not married", "Civil marriage", "Widow"], n),
        "NAME_HOUSING_TYPE": rng.choice(["House / apartment", "With parents", "Rented apartment"], n),
        "REGION_POPULATION_RELATIVE": rng.uniform(0.001, 0.07, n),
        "DAYS_BIRTH": -rng.integers(21 * 365, 69 * 365, n),
        "DAYS_EMPLOYED": days_employed,
        "DAYS_REGISTRATION": -rng.integers(0, 20000, n).astype(float),
        "DAYS_ID_PUBLISH": -rng.integers(0, 7000, n),
        "OWN_CAR_AGE": maybe_nan(rng.integers(0, 30, n), 0.65),
        "OCCUPATION_TYPE": pd.Series(rng.choice(["Laborers", "Sales staff", "Core staff", "Managers", "Drivers"], n))
        .where(rng.random(n) > 0.3),
        "REGION_RATING_CLIENT": np.clip(np.round(2 + 0.4 * risk + rng.normal(0, 0.5, n)), 1, 3).astype(int),
        "ORGANIZATION_TYPE": rng.choice(["Business Entity Type 3", "XNA", "Self-employed", "Other", "Medicine"], n),
        "EXT_SOURCE_1": maybe_nan(_sigmoid(-0.8 * risk + rng.normal(0, 0.8, n)), 0.55),
        "EXT_SOURCE_2": maybe_nan(_sigmoid(-1.0 * risk + rng.normal(0, 0.7, n)), 0.01),
        "EXT_SOURCE_3": maybe_nan(_sigmoid(-0.9 * risk + rng.normal(0, 0.8, n)), 0.2),
        "DAYS_LAST_PHONE_CHANGE": -rng.integers(0, 3000, n).astype(float),
        "AMT_REQ_CREDIT_BUREAU_YEAR": maybe_nan(rng.poisson(1.5, n), 0.13),
    })
    app.to_csv(out / "application_train.csv", index=False)

    # --- bureau + bureau_balance -------------------------------------------------
    n_bur = rng.poisson(2.5, n)
    bur_curr = np.repeat(ids, n_bur)
    bur_risk = np.repeat(risk, n_bur)
    m = len(bur_curr)
    bureau = pd.DataFrame({
        "SK_ID_CURR": bur_curr,
        "SK_ID_BUREAU": np.arange(5000001, 5000001 + m),
        "CREDIT_ACTIVE": rng.choice(["Closed", "Active", "Sold", "Bad debt"], m, p=[0.6, 0.37, 0.025, 0.005]),
        "CREDIT_CURRENCY": "currency 1",
        "DAYS_CREDIT": -rng.integers(0, 2900, m),
        "CREDIT_DAY_OVERDUE": np.where(rng.random(m) < _sigmoid(-4 + bur_risk), rng.integers(1, 90, m), 0),
        "DAYS_CREDIT_ENDDATE": maybe_nan(rng.integers(-2900, 3000, m), 0.06),
        "DAYS_ENDDATE_FACT": maybe_nan(-rng.integers(0, 2900, m), 0.37),
        "AMT_CREDIT_MAX_OVERDUE": maybe_nan(np.abs(rng.normal(0, 3000, m)) * (bur_risk > 1), 0.65),
        "CNT_CREDIT_PROLONG": rng.binomial(1, 0.005, m),
        "AMT_CREDIT_SUM": np.round(rng.lognormal(12, 1, m), -2),
        "AMT_CREDIT_SUM_DEBT": maybe_nan(np.round(rng.lognormal(10, 2, m), -2), 0.15),
        "AMT_CREDIT_SUM_LIMIT": maybe_nan(np.zeros(m), 0.35),
        "AMT_CREDIT_SUM_OVERDUE": np.where(rng.random(m) < 0.003, rng.uniform(100, 5000, m), 0.0),
        "CREDIT_TYPE": rng.choice(["Consumer credit", "Credit card", "Car loan", "Microloan"], m,
                                  p=[0.73, 0.23, 0.03, 0.01]),
        "DAYS_CREDIT_UPDATE": -rng.integers(0, 2900, m),
        "AMT_ANNUITY": maybe_nan(rng.uniform(0, 30000, m), 0.7),
    })
    bureau.to_csv(out / "bureau.csv", index=False)

    n_months = rng.integers(0, 13, m)
    bb_bureau = np.repeat(bureau["SK_ID_BUREAU"].to_numpy(), n_months)
    bb_risk = np.repeat(bur_risk, n_months)
    k = len(bb_bureau)
    late = rng.random(k) < _sigmoid(-3.5 + 1.2 * bb_risk)
    status = np.where(late, rng.choice(["1", "2", "3", "5"], k, p=[0.8, 0.12, 0.05, 0.03]),
                      rng.choice(["0", "C", "X"], k, p=[0.5, 0.35, 0.15]))
    bureau_balance = pd.DataFrame({
        "SK_ID_BUREAU": bb_bureau,
        "MONTHS_BALANCE": -np.concatenate([np.arange(c) for c in n_months]) if k else [],
        "STATUS": status,
    })
    bureau_balance.to_csv(out / "bureau_balance.csv", index=False)

    # --- previous applications ---------------------------------------------------
    n_prev = rng.poisson(2.0, n)
    prev_curr = np.repeat(ids, n_prev)
    prev_risk = np.repeat(risk, n_prev)
    p = len(prev_curr)
    refused = rng.random(p) < _sigmoid(-1.8 + 0.8 * prev_risk)
    status = np.where(refused, "Refused", rng.choice(["Approved", "Canceled", "Unused offer"], p, p=[0.8, 0.17, 0.03]))
    amt_app = np.round(rng.lognormal(11, 1, p), -2)
    days_decision = -rng.integers(1, 2900, p)
    previous = pd.DataFrame({
        "SK_ID_PREV": np.arange(2000001, 2000001 + p),
        "SK_ID_CURR": prev_curr,
        "NAME_CONTRACT_TYPE": rng.choice(["Cash loans", "Consumer loans", "Revolving loans"], p),
        "AMT_ANNUITY": maybe_nan(amt_app / rng.integers(6, 36, p), 0.2),
        "AMT_APPLICATION": amt_app,
        "AMT_CREDIT": np.round(amt_app * rng.uniform(0.9, 1.2, p), -2),
        "AMT_DOWN_PAYMENT": maybe_nan(rng.uniform(0, 5000, p), 0.5),
        "AMT_GOODS_PRICE": maybe_nan(amt_app, 0.2),
        "RATE_DOWN_PAYMENT": maybe_nan(rng.uniform(0, 0.3, p), 0.5),
        "NAME_CONTRACT_STATUS": status,
        "DAYS_DECISION": days_decision,
        "CNT_PAYMENT": maybe_nan(rng.choice([6, 12, 18, 24, 36], p), 0.2),
        "NAME_YIELD_GROUP": rng.choice(["XNA", "middle", "high", "low_normal", "low_action"], p),
        "DAYS_FIRST_DRAWING": np.where(rng.random(p) < 0.6, 365243, days_decision + 5),
        "DAYS_FIRST_DUE": days_decision + 30,
        "DAYS_LAST_DUE_1ST_VERSION": np.where(rng.random(p) < 0.1, 365243, days_decision + 400),
        "DAYS_LAST_DUE": np.where(rng.random(p) < 0.5, 365243, days_decision + 380),
        "DAYS_TERMINATION": np.where(rng.random(p) < 0.5, 365243, days_decision + 390),
    })
    previous.to_csv(out / "previous_application.csv", index=False)

    approved = previous[previous["NAME_CONTRACT_STATUS"] == "Approved"]
    appr_risk = prev_risk[(previous["NAME_CONTRACT_STATUS"] == "Approved").to_numpy()]

    # --- installments ------------------------------------------------------------
    n_inst = rng.integers(1, 12, len(approved))
    q = int(n_inst.sum())
    inst_risk = np.repeat(appr_risk, n_inst)
    due = np.repeat(approved["DAYS_DECISION"].to_numpy(), n_inst) + 30 * np.concatenate(
        [np.arange(1, c + 1) for c in n_inst])
    amt_inst = np.round(np.repeat(approved["AMT_CREDIT"].to_numpy() / 12, n_inst), 2)
    is_late = rng.random(q) < _sigmoid(-2.0 + 1.1 * inst_risk)
    installments = pd.DataFrame({
        "SK_ID_PREV": np.repeat(approved["SK_ID_PREV"].to_numpy(), n_inst),
        "SK_ID_CURR": np.repeat(approved["SK_ID_CURR"].to_numpy(), n_inst),
        "NUM_INSTALMENT_VERSION": 1.0,
        "NUM_INSTALMENT_NUMBER": np.concatenate([np.arange(1, c + 1) for c in n_inst]),
        "DAYS_INSTALMENT": due.astype(float),
        "DAYS_ENTRY_PAYMENT": maybe_nan(due + np.where(is_late, rng.integers(1, 60, q), -rng.integers(0, 15, q)), 0.01),
        "AMT_INSTALMENT": amt_inst,
        "AMT_PAYMENT": np.where(rng.random(q) < _sigmoid(-3 + inst_risk), amt_inst * 0.5, amt_inst),
    })
    installments.to_csv(out / "installments_payments.csv", index=False)

    # --- POS / cash monthly balance ----------------------------------------------
    n_pos = rng.integers(1, 10, len(approved))
    r = int(n_pos.sum())
    pos_risk = np.repeat(appr_risk, n_pos)
    total = np.repeat(rng.choice([6, 12, 24], len(approved)), n_pos)
    month_idx = np.concatenate([np.arange(c) for c in n_pos])
    pos_cash = pd.DataFrame({
        "SK_ID_PREV": np.repeat(approved["SK_ID_PREV"].to_numpy(), n_pos),
        "SK_ID_CURR": np.repeat(approved["SK_ID_CURR"].to_numpy(), n_pos),
        "MONTHS_BALANCE": -(month_idx + 1),
        "CNT_INSTALMENT": total.astype(float),
        "CNT_INSTALMENT_FUTURE": np.maximum(total - (np.repeat(n_pos, n_pos) - month_idx), 0).astype(float),
        "NAME_CONTRACT_STATUS": rng.choice(["Active", "Completed"], r, p=[0.9, 0.1]),
        "SK_DPD": np.where(rng.random(r) < _sigmoid(-4 + 1.2 * pos_risk), rng.integers(1, 40, r), 0),
        "SK_DPD_DEF": 0,
    })
    pos_cash.to_csv(out / "POS_CASH_balance.csv", index=False)

    # --- credit card monthly balance ---------------------------------------------
    has_card = rng.random(n) < 0.3
    card_curr, card_risk = ids[has_card], risk[has_card]
    n_cc = rng.integers(1, 12, len(card_curr))
    s = int(n_cc.sum())
    cc_risk = np.repeat(card_risk, n_cc)
    limit = np.repeat(rng.choice([45000, 90000, 135000, 225000], len(card_curr)), n_cc).astype(float)
    balance = limit * np.clip(_sigmoid(-0.5 + 0.9 * cc_risk + rng.normal(0, 0.5, s)), 0, 1)
    min_due = balance * 0.05
    credit_card = pd.DataFrame({
        "SK_ID_PREV": np.repeat(np.arange(3000001, 3000001 + len(card_curr)), n_cc),
        "SK_ID_CURR": np.repeat(card_curr, n_cc),
        "MONTHS_BALANCE": -(np.concatenate([np.arange(c) for c in n_cc]) + 1),
        "AMT_BALANCE": balance,
        "AMT_CREDIT_LIMIT_ACTUAL": limit,
        "AMT_DRAWINGS_CURRENT": rng.uniform(0, 20000, s),
        "CNT_DRAWINGS_CURRENT": rng.integers(0, 5, s),
        "AMT_INST_MIN_REGULARITY": min_due,
        "AMT_PAYMENT_TOTAL_CURRENT": np.where(rng.random(s) < _sigmoid(-2.5 + cc_risk), min_due * 0.5, min_due * 2),
        "NAME_CONTRACT_STATUS": "Active",
        "SK_DPD": np.where(rng.random(s) < _sigmoid(-4 + cc_risk), rng.integers(1, 30, s), 0),
        "SK_DPD_DEF": 0,
    })
    credit_card.to_csv(out / "credit_card_balance.csv", index=False)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/fixture")
    ap.add_argument("--n", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    print(make_fixture(args.out, args.n, args.seed))


if __name__ == "__main__":
    main()
