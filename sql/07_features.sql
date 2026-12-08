-- Final feature table: application + every history aggregate, one row per applicant.
-- LEFT JOIN keeps applicants with no history; their history columns stay NULL,
-- and "no history" is itself information the models can use.
CREATE OR REPLACE TABLE features AS
SELECT
    a.*,
    bu.* EXCLUDE (SK_ID_CURR),
    pr.* EXCLUDE (SK_ID_CURR),
    ins.* EXCLUDE (SK_ID_CURR),
    pos.* EXCLUDE (SK_ID_CURR),
    cc.* EXCLUDE (SK_ID_CURR),
    -- cross-table ratios
    bu.BUR_ACTIVE_DEBT_SUM / NULLIF(a.AMT_INCOME_TOTAL, 0) AS BUR_ACTIVE_DEBT_TO_INCOME,
    a.AMT_CREDIT / NULLIF(pr.PREV_AMT_APPLICATION_MEAN, 0) AS CREDIT_TO_PREV_APPLICATION
FROM app_features AS a
LEFT JOIN bureau_agg       AS bu  ON bu.SK_ID_CURR  = a.SK_ID_CURR
LEFT JOIN previous_agg     AS pr  ON pr.SK_ID_CURR  = a.SK_ID_CURR
LEFT JOIN installments_agg AS ins ON ins.SK_ID_CURR = a.SK_ID_CURR
LEFT JOIN pos_cash_agg     AS pos ON pos.SK_ID_CURR = a.SK_ID_CURR
LEFT JOIN credit_card_agg  AS cc  ON cc.SK_ID_CURR  = a.SK_ID_CURR;
