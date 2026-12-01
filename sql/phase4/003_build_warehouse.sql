DO $$
DECLARE
    missing_count BIGINT;
    duplicate_count BIGINT;
BEGIN
    SELECT COUNT(*) INTO missing_count
    FROM staging.loan_source
    WHERE NULLIF(BTRIM(id), '') IS NULL;

    IF missing_count > 0 THEN
        RAISE EXCEPTION
            'Load rejected: % rows contain missing loan IDs.',
            missing_count;
    END IF;

    SELECT COUNT(*) INTO duplicate_count
    FROM (
        SELECT id
        FROM staging.loan_source
        GROUP BY id
        HAVING COUNT(*) > 1
    ) duplicates;

    IF duplicate_count > 0 THEN
        RAISE EXCEPTION
            'Load rejected: % duplicate loan ID groups.',
            duplicate_count;
    END IF;
END;
$$;

TRUNCATE TABLE warehouse.fact_loan_snapshot RESTART IDENTITY;

INSERT INTO warehouse.dim_date (
    date_key,
    full_date,
    calendar_year,
    calendar_quarter,
    calendar_month,
    month_name,
    day_of_month,
    day_of_week
)
SELECT DISTINCT
    TO_CHAR(d, 'YYYYMMDD')::INTEGER,
    d,
    EXTRACT(YEAR FROM d)::SMALLINT,
    EXTRACT(QUARTER FROM d)::SMALLINT,
    EXTRACT(MONTH FROM d)::SMALLINT,
    TO_CHAR(d, 'FMMonth'),
    EXTRACT(DAY FROM d)::SMALLINT,
    TO_CHAR(d, 'DY')
FROM (
    SELECT issue_date AS d FROM staging.vw_typed_loan_source
    UNION
    SELECT last_payment_date FROM staging.vw_typed_loan_source
    UNION
    SELECT next_payment_date FROM staging.vw_typed_loan_source
    UNION
    SELECT last_credit_pull_date FROM staging.vw_typed_loan_source
) dates
WHERE d IS NOT NULL
ON CONFLICT (full_date) DO NOTHING;

INSERT INTO warehouse.dim_loan_grade (grade_code, subgrade_code)
SELECT DISTINCT grade_code, subgrade_code
FROM staging.vw_typed_loan_source
ON CONFLICT (grade_code, subgrade_code) DO NOTHING;

INSERT INTO warehouse.dim_loan_purpose (purpose_name)
SELECT DISTINCT purpose_name
FROM staging.vw_typed_loan_source
ON CONFLICT (purpose_name) DO NOTHING;

INSERT INTO warehouse.dim_state (state_code)
SELECT DISTINCT state_code
FROM staging.vw_typed_loan_source
ON CONFLICT (state_code) DO NOTHING;

INSERT INTO warehouse.dim_loan_term (term_label, term_months)
SELECT DISTINCT term_label, term_months
FROM staging.vw_typed_loan_source
ON CONFLICT (term_label) DO NOTHING;

INSERT INTO warehouse.dim_loan_status (status_name)
SELECT DISTINCT loan_status
FROM staging.vw_typed_loan_source
ON CONFLICT (status_name) DO NOTHING;

INSERT INTO warehouse.dim_income_band (band_code, sort_order)
VALUES
    ('<25k', 1),
    ('25k-50k', 2),
    ('50k-75k', 3),
    ('75k-100k', 4),
    ('100k-150k', 5),
    ('150k+', 6),
    ('(Missing/invalid)', 99)
ON CONFLICT (band_code) DO NOTHING;

INSERT INTO warehouse.dim_dti_band (band_code, sort_order)
VALUES
    ('0-10%', 1),
    ('10-20%', 2),
    ('20-30%', 3),
    ('30-40%', 4),
    ('40-100%', 5),
    ('(Missing/invalid)', 99)
ON CONFLICT (band_code) DO NOTHING;

INSERT INTO warehouse.dim_fico_band (band_code, sort_order)
VALUES
    ('<580', 1),
    ('580-619', 2),
    ('620-659', 3),
    ('660-699', 4),
    ('700-739', 5),
    ('740-779', 6),
    ('780+', 7),
    ('(Missing/invalid)', 99)
ON CONFLICT (band_code) DO NOTHING;

INSERT INTO warehouse.dim_borrower_segment (
    income_band_key,
    dti_band_key,
    fico_band_key
)
SELECT DISTINCT
    ib.income_band_key,
    db.dti_band_key,
    fb.fico_band_key
FROM staging.vw_typed_loan_source s
JOIN warehouse.dim_income_band ib
    ON ib.band_code = s.income_band_code
JOIN warehouse.dim_dti_band db
    ON db.band_code = s.dti_band_code
JOIN warehouse.dim_fico_band fb
    ON fb.band_code = s.fico_band_code
ON CONFLICT (
    income_band_key,
    dti_band_key,
    fico_band_key
) DO NOTHING;

INSERT INTO warehouse.fact_loan_snapshot (
    loan_id,
    issue_date,
    issue_date_key,
    issue_year,
    issue_month,

    last_payment_date,
    last_payment_date_key,
    next_payment_date,
    next_payment_date_key,
    last_credit_pull_date,
    last_credit_pull_date_key,

    loan_grade_key,
    purpose_key,
    state_key,
    term_key,
    loan_status_key,

    income_band_key,
    dti_band_key,
    fico_band_key,
    borrower_segment_key,

    requested_amount,
    funded_amount,
    investor_funded_amount,
    interest_rate_pct,
    installment_amount,
    annual_income,
    dti_pct,

    fico_range_low,
    fico_range_high,
    fico_midpoint,

    total_payment,
    investor_total_payment,
    principal_received,
    interest_received,
    late_fees_received,
    recoveries,
    collection_recovery_fee,

    outstanding_principal,
    investor_outstanding_principal,
    last_payment_amount,

    credit_history_months_at_issue,
    loan_to_household_income_ratio,
    household_annual_income,
    household_dti_pct
)
SELECT
    s.loan_id,

    s.issue_date,
    issue_date_dim.date_key,

    s.issue_year,
    s.issue_month,

    s.last_payment_date,
    last_payment_dim.date_key,

    s.next_payment_date,
    next_payment_dim.date_key,

    s.last_credit_pull_date,
    credit_pull_dim.date_key,

    g.loan_grade_key,
    p.purpose_key,
    st.state_key,
    t.term_key,
    ls.loan_status_key,

    ib.income_band_key,
    db.dti_band_key,
    fb.fico_band_key,
    bs.borrower_segment_key,

    s.requested_amount,
    s.funded_amount,
    s.investor_funded_amount,

    s.interest_rate_pct,
    s.installment_amount,
    s.annual_income,
    s.dti_pct,

    s.fico_range_low,
    s.fico_range_high,
    s.fico_midpoint,

    s.total_payment,
    s.investor_total_payment,
    s.principal_received,
    s.interest_received,
    s.late_fees_received,
    s.recoveries,
    s.collection_recovery_fee,

    s.outstanding_principal,
    s.investor_outstanding_principal,
    s.last_payment_amount,

    s.credit_history_months_at_issue,
    s.loan_to_household_income_ratio,
    s.household_annual_income,
    s.household_dti_pct

FROM staging.vw_typed_loan_source s

JOIN warehouse.dim_loan_grade g
    ON g.grade_code = s.grade_code
    AND g.subgrade_code = s.subgrade_code

JOIN warehouse.dim_loan_purpose p
    ON p.purpose_name = s.purpose_name

JOIN warehouse.dim_state st
    ON st.state_code = s.state_code

JOIN warehouse.dim_loan_term t
    ON t.term_label = s.term_label

JOIN warehouse.dim_loan_status ls
    ON ls.status_name = s.loan_status

JOIN warehouse.dim_income_band ib
    ON ib.band_code = s.income_band_code

JOIN warehouse.dim_dti_band db
    ON db.band_code = s.dti_band_code

JOIN warehouse.dim_fico_band fb
    ON fb.band_code = s.fico_band_code

JOIN warehouse.dim_borrower_segment bs
    ON bs.income_band_key = ib.income_band_key
    AND bs.dti_band_key = db.dti_band_key
    AND bs.fico_band_key = fb.fico_band_key

LEFT JOIN warehouse.dim_date issue_date_dim
    ON issue_date_dim.full_date = s.issue_date

LEFT JOIN warehouse.dim_date last_payment_dim
    ON last_payment_dim.full_date = s.last_payment_date

LEFT JOIN warehouse.dim_date next_payment_dim
    ON next_payment_dim.full_date = s.next_payment_date

LEFT JOIN warehouse.dim_date credit_pull_dim
    ON credit_pull_dim.full_date = s.last_credit_pull_date;

ANALYZE staging.loan_source;
ANALYZE warehouse.fact_loan_snapshot;