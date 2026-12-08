-- Monthly snapshots of earlier Home Credit credit cards.
CREATE OR REPLACE TABLE credit_card_agg AS
WITH c AS (
    SELECT
        *,
        AMT_BALANCE / NULLIF(AMT_CREDIT_LIMIT_ACTUAL, 0) AS UTILIZATION
    FROM credit_card_balance
)
SELECT
    SK_ID_CURR,
    COUNT(*)                                       AS CC_MONTHS,
    AVG(UTILIZATION)                               AS CC_UTILIZATION_MEAN,
    MAX(UTILIZATION)                               AS CC_UTILIZATION_MAX,
    AVG(UTILIZATION) FILTER (WHERE MONTHS_BALANCE >= -6) AS CC_UTILIZATION_LAST_6M,
    AVG(AMT_DRAWINGS_CURRENT)                      AS CC_DRAWINGS_MEAN,
    AVG(CNT_DRAWINGS_CURRENT)                      AS CC_DRAWINGS_COUNT_MEAN,
    -- paying less than the required minimum is an early warning sign
    AVG((AMT_PAYMENT_TOTAL_CURRENT < AMT_INST_MIN_REGULARITY)::DOUBLE) AS CC_BELOW_MIN_SHARE,
    MAX(SK_DPD)                                    AS CC_DPD_MAX,
    AVG((SK_DPD > 0)::DOUBLE)                      AS CC_DPD_SHARE
FROM c
GROUP BY SK_ID_CURR;
