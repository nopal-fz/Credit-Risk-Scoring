-- Monthly snapshots of earlier point-of-sale and cash loans.
-- SK_DPD = days past due that month. MONTHS_BALANCE = -1 is the latest month before the application.
CREATE OR REPLACE TABLE pos_cash_agg AS
WITH latest AS (
    -- the most recent snapshot of each loan
    SELECT
        SK_ID_CURR,
        SK_ID_PREV,
        arg_max(CNT_INSTALMENT_FUTURE, MONTHS_BALANCE) AS INSTALMENTS_LEFT,
        arg_max(CNT_INSTALMENT, MONTHS_BALANCE)        AS INSTALMENTS_TOTAL,
        arg_max(NAME_CONTRACT_STATUS, MONTHS_BALANCE)  AS LAST_STATUS
    FROM pos_cash_balance
    GROUP BY SK_ID_CURR, SK_ID_PREV
),
latest_agg AS (
    SELECT
        SK_ID_CURR,
        AVG(INSTALMENTS_LEFT / NULLIF(INSTALMENTS_TOTAL, 0)) AS POS_REMAINING_SHARE_MEAN,
        SUM((LAST_STATUS = 'Active')::INTEGER)               AS POS_ACTIVE_COUNT
    FROM latest
    GROUP BY SK_ID_CURR
),
monthly_agg AS (
    SELECT
        SK_ID_CURR,
        COUNT(*)                                       AS POS_MONTHS,
        COUNT(DISTINCT SK_ID_PREV)                     AS POS_LOANS,
        MAX(SK_DPD)                                    AS POS_DPD_MAX,
        AVG((SK_DPD > 0)::DOUBLE)                      AS POS_DPD_SHARE,
        MAX(SK_DPD_DEF)                                AS POS_DPD_DEF_MAX,
        AVG((SK_DPD > 0)::DOUBLE) FILTER (WHERE MONTHS_BALANCE >= -12) AS POS_DPD_SHARE_LAST_YEAR
    FROM pos_cash_balance
    GROUP BY SK_ID_CURR
)
SELECT *
FROM monthly_agg
LEFT JOIN latest_agg USING (SK_ID_CURR);
