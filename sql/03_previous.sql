-- Earlier applications the same person made at Home Credit (approved, refused, cancelled ...).
CREATE OR REPLACE TABLE previous_agg AS
WITH p AS (
    SELECT
        * REPLACE (
            NULLIF(DAYS_FIRST_DUE, 365243)            AS DAYS_FIRST_DUE,
            NULLIF(DAYS_LAST_DUE_1ST_VERSION, 365243) AS DAYS_LAST_DUE_1ST_VERSION,
            NULLIF(DAYS_LAST_DUE, 365243)             AS DAYS_LAST_DUE,
            NULLIF(DAYS_TERMINATION, 365243)          AS DAYS_TERMINATION
        )
    FROM previous_application
)
SELECT
    SK_ID_CURR,
    COUNT(*)                                                    AS PREV_COUNT,
    AVG((NAME_CONTRACT_STATUS = 'Approved')::DOUBLE)            AS PREV_APPROVED_SHARE,
    AVG((NAME_CONTRACT_STATUS = 'Refused')::DOUBLE)             AS PREV_REFUSED_SHARE,
    SUM((NAME_CONTRACT_STATUS = 'Refused')::INTEGER)            AS PREV_REFUSED_COUNT,
    SUM((NAME_CONTRACT_STATUS = 'Refused' AND DAYS_DECISION >= -365)::INTEGER) AS PREV_REFUSED_LAST_YEAR,
    MAX(DAYS_DECISION)                                          AS PREV_DAYS_DECISION_LAST,
    AVG(AMT_APPLICATION)                                        AS PREV_AMT_APPLICATION_MEAN,
    AVG(AMT_CREDIT / NULLIF(AMT_APPLICATION, 0))                AS PREV_CREDIT_TO_APPLICATION_MEAN,
    AVG(AMT_ANNUITY)                                            AS PREV_ANNUITY_MEAN,
    AVG(CNT_PAYMENT)                                            AS PREV_CNT_PAYMENT_MEAN,
    AVG(RATE_DOWN_PAYMENT)                                      AS PREV_RATE_DOWN_PAYMENT_MEAN,
    AVG((NAME_YIELD_GROUP = 'high')::DOUBLE)                    AS PREV_HIGH_YIELD_SHARE,
    AVG((NAME_CONTRACT_TYPE = 'Revolving loans')::DOUBLE)       AS PREV_REVOLVING_SHARE,
    -- approved loans whose planned end date is still in the future = probably still running
    SUM((NAME_CONTRACT_STATUS = 'Approved' AND DAYS_LAST_DUE_1ST_VERSION > 0)::INTEGER) AS PREV_RUNNING_COUNT
FROM p
GROUP BY SK_ID_CURR;
