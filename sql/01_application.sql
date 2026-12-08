-- One row per applicant: the application itself plus simple ratios.
-- DAYS_* columns count backwards from the application date (negative = in the past).
CREATE OR REPLACE TABLE app_features AS
WITH base AS (
    SELECT
        -- 365243 days (~1000 years) is a placeholder the data uses for "not employed / pensioner".
        * REPLACE (NULLIF(DAYS_EMPLOYED, 365243) AS DAYS_EMPLOYED),
        (DAYS_EMPLOYED = 365243)::INTEGER AS DAYS_EMPLOYED_ANOM
    FROM application
)
SELECT
    *,
    AMT_CREDIT  / NULLIF(AMT_INCOME_TOTAL, 0) AS CREDIT_TO_INCOME,
    AMT_ANNUITY / NULLIF(AMT_INCOME_TOTAL, 0) AS ANNUITY_TO_INCOME,
    AMT_ANNUITY / NULLIF(AMT_CREDIT, 0)       AS PAYMENT_RATE,      -- roughly 1 / term in months
    AMT_CREDIT  / NULLIF(AMT_GOODS_PRICE, 0)  AS CREDIT_TO_GOODS,
    DAYS_EMPLOYED / NULLIF(DAYS_BIRTH, 0)     AS EMPLOYED_TO_AGE,
    -DAYS_BIRTH / 365.25                      AS AGE_YEARS,
    -- list aggregates skip NULLs, so these use whichever external scores exist
    list_avg([EXT_SOURCE_1, EXT_SOURCE_2, EXT_SOURCE_3]) AS EXT_SOURCE_MEAN,
    list_min([EXT_SOURCE_1, EXT_SOURCE_2, EXT_SOURCE_3]) AS EXT_SOURCE_MIN,
    (EXT_SOURCE_1 IS NULL)::INTEGER + (EXT_SOURCE_2 IS NULL)::INTEGER + (EXT_SOURCE_3 IS NULL)::INTEGER
                                              AS EXT_SOURCE_N_MISSING
FROM base;
