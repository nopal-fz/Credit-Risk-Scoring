-- Repayment behaviour on earlier Home Credit loans: one row per payment.
-- A single installment can be paid in several rows (partial payments); we aggregate rows as-is.
CREATE OR REPLACE TABLE installments_agg AS
WITH i AS (
    SELECT
        SK_ID_CURR,
        DAYS_INSTALMENT,
        AMT_INSTALMENT,
        AMT_PAYMENT,
        DAYS_ENTRY_PAYMENT - DAYS_INSTALMENT AS DAYS_LATE,     -- > 0 means paid after the due date
        AMT_INSTALMENT - AMT_PAYMENT         AS AMT_SHORT      -- > 0 means paid less than due
    FROM installments_payments
)
SELECT
    SK_ID_CURR,
    COUNT(*)                                       AS INST_COUNT,
    AVG((DAYS_LATE > 0)::DOUBLE)                   AS INST_LATE_SHARE,
    AVG((DAYS_LATE > 30)::DOUBLE)                  AS INST_LATE30_SHARE,
    AVG(GREATEST(DAYS_LATE, 0))                    AS INST_DAYS_LATE_MEAN,
    MAX(DAYS_LATE)                                 AS INST_DAYS_LATE_MAX,
    AVG((AMT_SHORT > 0)::DOUBLE)                   AS INST_UNDERPAID_SHARE,
    SUM(GREATEST(AMT_SHORT, 0))                    AS INST_UNDERPAID_SUM,
    AVG(AMT_PAYMENT / NULLIF(AMT_INSTALMENT, 0))   AS INST_PAID_RATIO_MEAN,
    AVG((DAYS_LATE > 0)::DOUBLE) FILTER (WHERE DAYS_INSTALMENT >= -365) AS INST_LATE_SHARE_LAST_YEAR,
    AVG(GREATEST(DAYS_LATE, 0))  FILTER (WHERE DAYS_INSTALMENT >= -365) AS INST_DAYS_LATE_MEAN_LAST_YEAR
FROM i
GROUP BY SK_ID_CURR;
