-- Portfolio overview
SELECT *
FROM analytics.vw_portfolio_overview;


-- Grade performance
SELECT *
FROM analytics.vw_grade_performance
ORDER BY grade;


-- Top 15 states by funded amount
SELECT *
FROM analytics.vw_state_performance
ORDER BY funded_amount_rank
LIMIT 15;


-- Vintage performance with LAG()
SELECT *
FROM analytics.vw_vintage_performance
ORDER BY issue_year NULLS LAST;


-- Monthly funding trends with LAG()
SELECT *
FROM analytics.vw_monthly_origination_trends
ORDER BY issue_month;


-- Top purposes using a CTE and DENSE_RANK
WITH purpose_totals AS (
    SELECT
        purpose,
        loan_count,
        funded_amount_usd
    FROM analytics.vw_purpose_performance
),
ranked AS (
    SELECT
        *,
        DENSE_RANK() OVER (
            ORDER BY funded_amount_usd DESC
        ) AS funding_rank
    FROM purpose_totals
)
SELECT *
FROM ranked
WHERE funding_rank <= 10
ORDER BY funding_rank;


-- Grade-level pricing
SELECT *
FROM analytics.vw_pricing_by_grade
ORDER BY grade;


-- Borrower financial profile segmentation
SELECT *
FROM analytics.vw_borrower_segment_performance
ORDER BY funded_amount_usd DESC;


-- SQL versus Python KPI reconciliation
SELECT *
FROM analytics.vw_python_kpi_reconciliation
ORDER BY kpi;


-- Query plan example
EXPLAIN
SELECT *
FROM analytics.vw_grade_performance
ORDER BY funded_amount_usd DESC;