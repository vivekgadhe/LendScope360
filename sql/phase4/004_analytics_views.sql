CREATE OR REPLACE VIEW analytics.vw_portfolio_overview AS
SELECT
    COUNT(*)::BIGINT AS loan_record_count,

    COALESCE(SUM(f.requested_amount), 0)
        AS total_requested_amount_usd,

    COALESCE(SUM(f.funded_amount), 0)
        AS total_funded_amount_usd,

    AVG(f.requested_amount)
        AS average_requested_loan_usd,

    AVG(f.funded_amount)
        AS average_funded_loan_usd,

    AVG(f.interest_rate_pct)
        AS average_interest_rate_pct,

    COUNT(*) FILTER (
        WHERE s.status_name = 'Fully Paid'
    )::BIGINT AS fully_paid_loan_count,

    COUNT(*) FILTER (
        WHERE s.status_name = 'Charged Off'
    )::BIGINT AS charged_off_loan_count,

    COUNT(*) FILTER (
        WHERE s.status_name IN ('Fully Paid', 'Charged Off')
    )::BIGINT AS resolved_loan_count,

    (
        100.0 * COUNT(*) FILTER (
            WHERE s.status_name = 'Charged Off'
        )
        / NULLIF(
            COUNT(*) FILTER (
                WHERE s.status_name IN ('Fully Paid', 'Charged Off')
            ), 0
        )
    ) AS resolved_cohort_default_rate_pct,

    COALESCE(SUM(f.total_payment), 0)
        AS total_payments_received_usd,

    COALESCE(SUM(f.recoveries), 0)
        AS total_recoveries_usd,

    COALESCE(SUM(f.principal_received), 0)
        AS principal_received_usd,

    COALESCE(SUM(f.interest_received), 0)
        AS interest_received_usd

FROM warehouse.fact_loan_snapshot f
JOIN warehouse.dim_loan_status s USING (loan_status_key);


CREATE OR REPLACE VIEW analytics.vw_loan_status_distribution AS
SELECT
    s.status_name AS loan_status,
    COUNT(*)::BIGINT AS loan_count,
    SUM(f.funded_amount) AS funded_amount_usd,
    AVG(f.interest_rate_pct) AS average_interest_rate_pct
FROM warehouse.fact_loan_snapshot f
JOIN warehouse.dim_loan_status s USING (loan_status_key)
GROUP BY s.status_name;


CREATE OR REPLACE VIEW analytics.vw_grade_performance AS
WITH grouped AS (
    SELECT
        g.grade_code AS grade,

        COUNT(*)::BIGINT AS loan_count,

        SUM(f.funded_amount) AS funded_amount_usd,

        AVG(f.interest_rate_pct)
            AS average_interest_rate_pct,

        COUNT(*) FILTER (
            WHERE s.status_name = 'Fully Paid'
        )::BIGINT AS fully_paid_count,

        COUNT(*) FILTER (
            WHERE s.status_name = 'Charged Off'
        )::BIGINT AS charged_off_count,

        COUNT(*) FILTER (
            WHERE s.status_name IN ('Fully Paid', 'Charged Off')
        )::BIGINT AS resolved_count

    FROM warehouse.fact_loan_snapshot f
    JOIN warehouse.dim_loan_grade g USING (loan_grade_key)
    JOIN warehouse.dim_loan_status s USING (loan_status_key)

    GROUP BY g.grade_code
)
SELECT
    *,

    100.0 * charged_off_count
        / NULLIF(resolved_count, 0)
        AS resolved_cohort_default_rate_pct,

    DENSE_RANK() OVER (
        ORDER BY funded_amount_usd DESC
    ) AS funded_amount_rank,

    100.0 * funded_amount_usd
        / NULLIF(SUM(funded_amount_usd) OVER (), 0)
        AS funded_portfolio_share_pct

FROM grouped;


CREATE OR REPLACE VIEW analytics.vw_subgrade_performance AS
SELECT
    g.subgrade_code AS subgrade,
    COUNT(*)::BIGINT AS loan_count,
    SUM(f.funded_amount) AS funded_amount_usd,
    AVG(f.interest_rate_pct) AS average_interest_rate_pct,

    COUNT(*) FILTER (
        WHERE s.status_name = 'Charged Off'
    )::BIGINT AS charged_off_count,

    COUNT(*) FILTER (
        WHERE s.status_name IN ('Fully Paid', 'Charged Off')
    )::BIGINT AS resolved_count,

    100.0 * COUNT(*) FILTER (
        WHERE s.status_name = 'Charged Off'
    ) / NULLIF(
        COUNT(*) FILTER (
            WHERE s.status_name IN ('Fully Paid', 'Charged Off')
        ), 0
    ) AS resolved_cohort_default_rate_pct

FROM warehouse.fact_loan_snapshot f
JOIN warehouse.dim_loan_grade g USING (loan_grade_key)
JOIN warehouse.dim_loan_status s USING (loan_status_key)
GROUP BY g.subgrade_code;


CREATE OR REPLACE VIEW analytics.vw_purpose_performance AS
WITH grouped AS (
    SELECT
        p.purpose_name AS purpose,
        COUNT(*)::BIGINT AS loan_count,
        SUM(f.funded_amount) AS funded_amount_usd,
        AVG(f.interest_rate_pct) AS average_interest_rate_pct,

        COUNT(*) FILTER (
            WHERE s.status_name = 'Fully Paid'
        )::BIGINT AS fully_paid_count,

        COUNT(*) FILTER (
            WHERE s.status_name = 'Charged Off'
        )::BIGINT AS charged_off_count,

        COUNT(*) FILTER (
            WHERE s.status_name IN ('Fully Paid', 'Charged Off')
        )::BIGINT AS resolved_count

    FROM warehouse.fact_loan_snapshot f
    JOIN warehouse.dim_loan_purpose p USING (purpose_key)
    JOIN warehouse.dim_loan_status s USING (loan_status_key)

    GROUP BY p.purpose_name
)
SELECT
    *,

    100.0 * charged_off_count
        / NULLIF(resolved_count, 0)
        AS resolved_cohort_default_rate_pct,

    DENSE_RANK() OVER (
        ORDER BY funded_amount_usd DESC
    ) AS funded_amount_rank

FROM grouped;


CREATE OR REPLACE VIEW analytics.vw_state_performance AS
WITH grouped AS (
    SELECT
        d.state_code AS state,
        COUNT(*)::BIGINT AS loan_count,
        SUM(f.funded_amount) AS funded_amount_usd,
        AVG(f.interest_rate_pct) AS average_interest_rate_pct,

        COUNT(*) FILTER (
            WHERE s.status_name = 'Charged Off'
        )::BIGINT AS charged_off_count,

        COUNT(*) FILTER (
            WHERE s.status_name IN ('Fully Paid', 'Charged Off')
        )::BIGINT AS resolved_count

    FROM warehouse.fact_loan_snapshot f
    JOIN warehouse.dim_state d USING (state_key)
    JOIN warehouse.dim_loan_status s USING (loan_status_key)

    GROUP BY d.state_code
)
SELECT
    *,

    DENSE_RANK() OVER (
        ORDER BY funded_amount_usd DESC
    ) AS funded_amount_rank,

    100.0 * charged_off_count
        / NULLIF(resolved_count, 0)
        AS resolved_cohort_default_rate_pct

FROM grouped;


CREATE OR REPLACE VIEW analytics.vw_term_performance AS
SELECT
    t.term_label,
    t.term_months,

    COUNT(*)::BIGINT AS loan_count,

    SUM(f.funded_amount) AS funded_amount_usd,

    AVG(f.interest_rate_pct) AS average_interest_rate_pct,

    COUNT(*) FILTER (
        WHERE s.status_name = 'Charged Off'
    )::BIGINT AS charged_off_count,

    COUNT(*) FILTER (
        WHERE s.status_name IN ('Fully Paid', 'Charged Off')
    )::BIGINT AS resolved_count,

    100.0 * COUNT(*) FILTER (
        WHERE s.status_name = 'Charged Off'
    ) / NULLIF(
        COUNT(*) FILTER (
            WHERE s.status_name IN ('Fully Paid', 'Charged Off')
        ), 0
    ) AS resolved_cohort_default_rate_pct

FROM warehouse.fact_loan_snapshot f
JOIN warehouse.dim_loan_term t USING (term_key)
JOIN warehouse.dim_loan_status s USING (loan_status_key)

GROUP BY t.term_label, t.term_months;


CREATE OR REPLACE VIEW analytics.vw_vintage_performance AS
WITH yearly AS (
    SELECT
        f.issue_year,
        COUNT(*)::BIGINT AS loan_count,
        SUM(f.funded_amount) AS funded_amount_usd,
        AVG(f.interest_rate_pct) AS average_interest_rate_pct,

        COUNT(*) FILTER (
            WHERE s.status_name = 'Fully Paid'
        )::BIGINT AS fully_paid_count,

        COUNT(*) FILTER (
            WHERE s.status_name = 'Charged Off'
        )::BIGINT AS charged_off_count,

        COUNT(*) FILTER (
            WHERE s.status_name IN ('Fully Paid', 'Charged Off')
        )::BIGINT AS resolved_count

    FROM warehouse.fact_loan_snapshot f
    JOIN warehouse.dim_loan_status s USING (loan_status_key)

    GROUP BY f.issue_year
),
rates AS (
    SELECT
        *,
        100.0 * charged_off_count
            / NULLIF(resolved_count, 0)
            AS resolved_cohort_default_rate_pct
    FROM yearly
)
SELECT
    *,

    LAG(resolved_cohort_default_rate_pct) OVER (
        ORDER BY issue_year NULLS LAST
    ) AS previous_vintage_default_rate_pct,

    ROW_NUMBER() OVER (
        ORDER BY issue_year NULLS LAST
    ) AS vintage_sequence

FROM rates;


CREATE OR REPLACE VIEW analytics.vw_monthly_origination_trends AS
WITH monthly AS (
    SELECT
        issue_month,
        COUNT(*)::BIGINT AS loan_count,
        SUM(funded_amount) AS funded_amount_usd,
        AVG(interest_rate_pct) AS average_interest_rate_pct
    FROM warehouse.fact_loan_snapshot
    GROUP BY issue_month
)
SELECT
    *,

    LAG(funded_amount_usd) OVER (
        ORDER BY issue_month
    ) AS previous_month_funded_usd,

    funded_amount_usd
        - LAG(funded_amount_usd) OVER (
            ORDER BY issue_month
        ) AS month_over_month_funded_change_usd

FROM monthly;


CREATE OR REPLACE VIEW analytics.vw_income_band_performance AS
SELECT
    b.band_code AS income_band,
    b.sort_order,

    COUNT(*)::BIGINT AS loan_count,

    SUM(f.funded_amount) AS funded_amount_usd,

    AVG(f.annual_income) AS average_annual_income_usd,

    AVG(f.interest_rate_pct) AS average_interest_rate_pct,

    COUNT(*) FILTER (
        WHERE s.status_name = 'Charged Off'
    )::BIGINT AS charged_off_count,

    COUNT(*) FILTER (
        WHERE s.status_name IN ('Fully Paid', 'Charged Off')
    )::BIGINT AS resolved_count,

    100.0 * COUNT(*) FILTER (
        WHERE s.status_name = 'Charged Off'
    ) / NULLIF(
        COUNT(*) FILTER (
            WHERE s.status_name IN ('Fully Paid', 'Charged Off')
        ), 0
    ) AS resolved_cohort_default_rate_pct

FROM warehouse.fact_loan_snapshot f
JOIN warehouse.dim_income_band b USING (income_band_key)
JOIN warehouse.dim_loan_status s USING (loan_status_key)

GROUP BY b.band_code, b.sort_order;


CREATE OR REPLACE VIEW analytics.vw_dti_band_performance AS
SELECT
    b.band_code AS dti_band,
    b.sort_order,

    COUNT(*)::BIGINT AS loan_count,

    SUM(f.funded_amount) AS funded_amount_usd,

    AVG(f.dti_pct) AS average_dti_pct,

    COUNT(*) FILTER (
        WHERE s.status_name = 'Charged Off'
    )::BIGINT AS charged_off_count,

    COUNT(*) FILTER (
        WHERE s.status_name IN ('Fully Paid', 'Charged Off')
    )::BIGINT AS resolved_count,

    100.0 * COUNT(*) FILTER (
        WHERE s.status_name = 'Charged Off'
    ) / NULLIF(
        COUNT(*) FILTER (
            WHERE s.status_name IN ('Fully Paid', 'Charged Off')
        ), 0
    ) AS resolved_cohort_default_rate_pct

FROM warehouse.fact_loan_snapshot f
JOIN warehouse.dim_dti_band b USING (dti_band_key)
JOIN warehouse.dim_loan_status s USING (loan_status_key)

GROUP BY b.band_code, b.sort_order;


CREATE OR REPLACE VIEW analytics.vw_fico_band_performance AS
SELECT
    b.band_code AS fico_band,
    b.sort_order,

    COUNT(*)::BIGINT AS loan_count,

    SUM(f.funded_amount) AS funded_amount_usd,

    AVG(f.fico_midpoint) AS average_fico_midpoint,

    COUNT(*) FILTER (
        WHERE s.status_name = 'Charged Off'
    )::BIGINT AS charged_off_count,

    COUNT(*) FILTER (
        WHERE s.status_name IN ('Fully Paid', 'Charged Off')
    )::BIGINT AS resolved_count,

    100.0 * COUNT(*) FILTER (
        WHERE s.status_name = 'Charged Off'
    ) / NULLIF(
        COUNT(*) FILTER (
            WHERE s.status_name IN ('Fully Paid', 'Charged Off')
        ), 0
    ) AS resolved_cohort_default_rate_pct

FROM warehouse.fact_loan_snapshot f
JOIN warehouse.dim_fico_band b USING (fico_band_key)
JOIN warehouse.dim_loan_status s USING (loan_status_key)

GROUP BY b.band_code, b.sort_order;


CREATE OR REPLACE VIEW analytics.vw_borrower_segment_performance AS
SELECT
    ib.band_code AS income_band,
    db.band_code AS dti_band,
    fb.band_code AS fico_band,

    COUNT(*)::BIGINT AS loan_count,

    SUM(f.funded_amount) AS funded_amount_usd,

    AVG(f.interest_rate_pct) AS average_interest_rate_pct,

    COUNT(*) FILTER (
        WHERE s.status_name = 'Charged Off'
    )::BIGINT AS charged_off_count,

    COUNT(*) FILTER (
        WHERE s.status_name IN ('Fully Paid', 'Charged Off')
    )::BIGINT AS resolved_count,

    100.0 * COUNT(*) FILTER (
        WHERE s.status_name = 'Charged Off'
    ) / NULLIF(
        COUNT(*) FILTER (
            WHERE s.status_name IN ('Fully Paid', 'Charged Off')
        ), 0
    ) AS resolved_cohort_default_rate_pct

FROM warehouse.fact_loan_snapshot f

JOIN warehouse.dim_income_band ib USING (income_band_key)
JOIN warehouse.dim_dti_band db USING (dti_band_key)
JOIN warehouse.dim_fico_band fb USING (fico_band_key)
JOIN warehouse.dim_loan_status s USING (loan_status_key)

GROUP BY
    ib.band_code,
    db.band_code,
    fb.band_code;


CREATE OR REPLACE VIEW analytics.vw_pricing_by_grade AS
SELECT
    g.grade_code AS grade,

    COUNT(*)::BIGINT AS loan_count,

    AVG(f.interest_rate_pct)
        AS arithmetic_average_interest_rate_pct,

    SUM(f.interest_rate_pct * f.funded_amount)
        / NULLIF(
            SUM(f.funded_amount)
                FILTER (WHERE f.interest_rate_pct IS NOT NULL),
            0
        ) AS funded_amount_weighted_interest_rate_pct,

    SUM(f.funded_amount) AS funded_amount_usd

FROM warehouse.fact_loan_snapshot f
JOIN warehouse.dim_loan_grade g USING (loan_grade_key)

GROUP BY g.grade_code;


CREATE OR REPLACE VIEW analytics.vw_python_kpi_reconciliation AS
WITH overview AS (
    SELECT * FROM analytics.vw_portfolio_overview
),
actual AS (
    SELECT 'loan_record_count'::TEXT AS kpi,
           loan_record_count::NUMERIC AS actual_value FROM overview

    UNION ALL SELECT 'total_requested_amount_usd',
           total_requested_amount_usd FROM overview

    UNION ALL SELECT 'total_funded_amount_usd',
           total_funded_amount_usd FROM overview

    UNION ALL SELECT 'average_requested_loan_usd',
           average_requested_loan_usd FROM overview

    UNION ALL SELECT 'average_funded_loan_usd',
           average_funded_loan_usd FROM overview

    UNION ALL SELECT 'average_interest_rate_pct',
           average_interest_rate_pct FROM overview

    UNION ALL SELECT 'fully_paid_loan_count',
           fully_paid_loan_count::NUMERIC FROM overview

    UNION ALL SELECT 'charged_off_loan_count',
           charged_off_loan_count::NUMERIC FROM overview

    UNION ALL SELECT 'resolved_loan_count',
           resolved_loan_count::NUMERIC FROM overview

    UNION ALL SELECT 'resolved_cohort_default_rate_pct',
           resolved_cohort_default_rate_pct FROM overview

    UNION ALL SELECT 'total_payments_received_usd',
           total_payments_received_usd FROM overview

    UNION ALL SELECT 'total_recoveries_usd',
           total_recoveries_usd FROM overview

    UNION ALL SELECT 'principal_received_usd',
           principal_received_usd FROM overview

    UNION ALL SELECT 'interest_received_usd',
           interest_received_usd FROM overview
)
SELECT
    p.kpi,
    p.value AS expected_value,
    a.actual_value,
    a.actual_value - p.value AS difference,

    CASE
        WHEN a.actual_value IS NULL THEN FALSE

        WHEN p.kpi IN (
            'loan_record_count',
            'fully_paid_loan_count',
            'charged_off_loan_count',
            'resolved_loan_count'
        )
        THEN a.actual_value = p.value

        WHEN p.kpi LIKE '%_usd'
        THEN ABS(a.actual_value - p.value) <= 1.00

        ELSE ABS(a.actual_value - p.value) <= 0.0001
    END AS is_match

FROM staging.phase3_kpi_snapshot p
LEFT JOIN actual a USING (kpi);