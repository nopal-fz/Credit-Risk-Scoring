import pandas as pd


def test_one_row_per_applicant(features_path, raw_dir):
    feats = pd.read_parquet(features_path)
    app = pd.read_csv(raw_dir / "application_train.csv")
    assert len(feats) == len(app)
    assert feats["SK_ID_CURR"].is_unique


def test_days_employed_placeholder_removed(features_path, raw_dir):
    feats = pd.read_parquet(features_path).set_index("SK_ID_CURR")
    app = pd.read_csv(raw_dir / "application_train.csv").set_index("SK_ID_CURR")
    anom = app["DAYS_EMPLOYED"] == 365243
    assert feats.loc[anom.index[anom], "DAYS_EMPLOYED"].isna().all()
    assert (feats.loc[anom.index[anom], "DAYS_EMPLOYED_ANOM"] == 1).all()
    assert feats["DAYS_EMPLOYED"].max() < 0


def test_history_aggregates_match_pandas(features_path, raw_dir):
    """Recompute two SQL aggregates in pandas and compare."""
    feats = pd.read_parquet(features_path).set_index("SK_ID_CURR")

    bureau = pd.read_csv(raw_dir / "bureau.csv")
    active = bureau.assign(a=bureau["CREDIT_ACTIVE"].eq("Active")).groupby("SK_ID_CURR")["a"].sum()
    pd.testing.assert_series_equal(
        feats.loc[active.index, "BUR_ACTIVE_COUNT"].astype(int), active.astype(int), check_names=False)

    inst = pd.read_csv(raw_dir / "installments_payments.csv")
    late = (inst["DAYS_ENTRY_PAYMENT"] - inst["DAYS_INSTALMENT"]) > 0
    # NULL payment dates are NULL in SQL (ignored by AVG); mirror that
    late = late.astype(float).where(inst["DAYS_ENTRY_PAYMENT"].notna())
    share = late.groupby(inst["SK_ID_CURR"]).mean()
    pd.testing.assert_series_equal(
        feats.loc[share.index, "INST_LATE_SHARE"], share, check_names=False, rtol=1e-9)


def test_applicants_without_history_kept(features_path, raw_dir):
    feats = pd.read_parquet(features_path)
    bureau_ids = set(pd.read_csv(raw_dir / "bureau.csv")["SK_ID_CURR"])
    no_bureau = feats[~feats["SK_ID_CURR"].isin(bureau_ids)]
    assert len(no_bureau) > 0
    assert no_bureau["BUR_COUNT"].isna().all()
