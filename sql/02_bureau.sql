-- Credit history at other lenders, reported by the credit bureau.
-- bureau: one row per external loan. bureau_balance: one row per external loan per month.

-- Step 1: monthly status -> one row per external loan.
-- STATUS: C = closed, X = unknown, 0 = no delay, 1..5 = days-past-due bucket (1 = 1-30 days ... 5 = 120+).
CREATE OR REPLACE TABLE bureau_balance_agg AS
SELECT
    SK_ID_BUREAU,
    COUNT(*) AS BB_MONTHS,
    AVG((STATUS IN ('1', '2', '3', '4', '5'))::DOUBLE) AS BB_DPD_SHARE,
    MAX(CASE WHEN STATUS IN ('1', '2', '3', '4', '5') THEN CAST(STATUS AS INTEGER) ELSE 0 END) AS BB_MAX_DPD_BUCKET
FROM bureau_balance
GROUP BY SK_ID_BUREAU;

-- Step 2: external loans -> one row per applicant.
CREATE OR REPLACE TABLE bureau_agg AS
SELECT
    b.SK_ID_CURR,
    COUNT(*)                                              AS BUR_COUNT,
    SUM((b.CREDIT_ACTIVE = 'Active')::INTEGER)            AS BUR_ACTIVE_COUNT,
    AVG((b.CREDIT_ACTIVE = 'Active')::DOUBLE)             AS BUR_ACTIVE_SHARE,
    SUM((b.CREDIT_ACTIVE = 'Bad debt')::INTEGER)          AS BUR_BAD_DEBT_COUNT,
    SUM((b.DAYS_CREDIT >= -365)::INTEGER)                 AS BUR_COUNT_LAST_YEAR,
    MIN(b.DAYS_CREDIT)                                    AS BUR_DAYS_CREDIT_MIN,   -- oldest loan
    MAX(b.DAYS_CREDIT)                                    AS BUR_DAYS_CREDIT_MAX,   -- newest loan
    MAX(b.CREDIT_DAY_OVERDUE)                             AS BUR_DAY_OVERDUE_MAX,
    MAX(b.AMT_CREDIT_MAX_OVERDUE)                         AS BUR_AMT_MAX_OVERDUE,
    SUM(b.AMT_CREDIT_SUM_OVERDUE)                         AS BUR_AMT_OVERDUE_SUM,
    SUM(b.CNT_CREDIT_PROLONG)                             AS BUR_PROLONG_SUM,
    SUM(b.AMT_CREDIT_SUM)                                 AS BUR_CREDIT_SUM,
    SUM(b.AMT_CREDIT_SUM_DEBT)                            AS BUR_DEBT_SUM,
    SUM(b.AMT_CREDIT_SUM_DEBT) FILTER (WHERE b.CREDIT_ACTIVE = 'Active') AS BUR_ACTIVE_DEBT_SUM,
    SUM(b.AMT_CREDIT_SUM_DEBT) / NULLIF(SUM(b.AMT_CREDIT_SUM), 0)        AS BUR_DEBT_RATIO,
    AVG(b.DAYS_CREDIT_ENDDATE) FILTER (WHERE b.CREDIT_ACTIVE = 'Active') AS BUR_ACTIVE_ENDDATE_MEAN,
    COUNT(DISTINCT b.CREDIT_TYPE)                         AS BUR_CREDIT_TYPES,
    SUM((b.CREDIT_TYPE = 'Credit card')::INTEGER)         AS BUR_CREDIT_CARD_COUNT,
    SUM((b.CREDIT_TYPE = 'Microloan')::INTEGER)           AS BUR_MICROLOAN_COUNT,
    AVG(bb.BB_DPD_SHARE)                                  AS BUR_BB_DPD_SHARE_MEAN,
    MAX(bb.BB_MAX_DPD_BUCKET)                             AS BUR_BB_MAX_DPD_BUCKET
FROM bureau AS b
LEFT JOIN bureau_balance_agg AS bb USING (SK_ID_BUREAU)
GROUP BY b.SK_ID_CURR;
