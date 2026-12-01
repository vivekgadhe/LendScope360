CREATE SCHEMA IF NOT EXISTS staging;
CREATE SCHEMA IF NOT EXISTS warehouse;
CREATE SCHEMA IF NOT EXISTS analytics;

CREATE TABLE IF NOT EXISTS staging.loan_source (
    id TEXT,
    issue_d TEXT,
    term TEXT,
    grade TEXT,
    sub_grade TEXT,
    purpose TEXT,
    addr_state TEXT,
    loan_amnt TEXT,
    funded_amnt TEXT,
    funded_amnt_inv TEXT,
    int_rate TEXT,
    installment TEXT,
    annual_inc TEXT,
    dti TEXT,
    fico_range_low TEXT,
    fico_range_high TEXT,
    loan_status TEXT,
    total_pymnt TEXT,
    total_pymnt_inv TEXT,
    total_rec_prncp TEXT,
    total_rec_int TEXT,
    total_rec_late_fee TEXT,
    recoveries TEXT,
    collection_recovery_fee TEXT,
    out_prncp TEXT,
    out_prncp_inv TEXT,
    last_pymnt_d TEXT,
    last_pymnt_amnt TEXT,
    next_pymnt_d TEXT,
    last_credit_pull_d TEXT,
    p2_fico_midpoint TEXT,
    p2_credit_history_months_at_issue TEXT,
    p2_loan_to_household_income_ratio TEXT,
    p2_household_annual_income_validated TEXT,
    p2_household_dti_validated_pct TEXT,
    issue_year TEXT,
    issue_month TEXT
);

CREATE TABLE IF NOT EXISTS staging.phase3_aggregate_snapshot (
    dimension_name TEXT NOT NULL,
    dimension_value TEXT NOT NULL,
    payload JSONB NOT NULL,
    loaded_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (dimension_name, dimension_value)
);

CREATE TABLE IF NOT EXISTS staging.phase3_kpi_snapshot (
    kpi TEXT PRIMARY KEY,
    value NUMERIC NOT NULL,
    loaded_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE OR REPLACE FUNCTION warehouse.try_numeric(p_value TEXT)
RETURNS NUMERIC
LANGUAGE plpgsql
IMMUTABLE
PARALLEL SAFE
AS $$
DECLARE
    v TEXT;
BEGIN
    v := NULLIF(BTRIM(p_value), '');

    IF v IS NULL THEN
        RETURN NULL;
    END IF;

    v := REPLACE(REPLACE(REPLACE(v, ',', ''), '$', ''), '%', '');

    IF v ~ '^\([0-9]+(\.[0-9]+)?\)$' THEN
        v := '-' || SUBSTRING(v FROM 2 FOR LENGTH(v) - 2);
    END IF;

    IF v !~ '^[+-]?([0-9]+(\.[0-9]*)?|\.[0-9]+)([eE][+-]?[0-9]+)?$' THEN
        RETURN NULL;
    END IF;

    RETURN v::NUMERIC;

EXCEPTION WHEN OTHERS THEN
    RETURN NULL;
END;
$$;

CREATE OR REPLACE FUNCTION warehouse.try_smallint(p_value TEXT)
RETURNS SMALLINT
LANGUAGE plpgsql
IMMUTABLE
PARALLEL SAFE
AS $$
DECLARE
    v NUMERIC;
BEGIN
    v := warehouse.try_numeric(p_value);

    IF v IS NULL THEN
        RETURN NULL;
    END IF;

    RETURN v::SMALLINT;

EXCEPTION WHEN OTHERS THEN
    RETURN NULL;
END;
$$;

CREATE OR REPLACE FUNCTION warehouse.try_date(p_value TEXT)
RETURNS DATE
LANGUAGE plpgsql
IMMUTABLE
PARALLEL SAFE
AS $$
DECLARE
    v TEXT;
    m INTEGER;
    y INTEGER;
BEGIN
    v := NULLIF(BTRIM(p_value), '');

    IF v IS NULL THEN
        RETURN NULL;
    END IF;

    IF v ~ '^[0-9]{4}-[0-9]{2}-[0-9]{2}$' THEN
        RETURN v::DATE;
    END IF;

    IF v ~ '^[0-9]{4}-[0-9]{2}$' THEN
        RETURN make_date(
            LEFT(v, 4)::INTEGER,
            RIGHT(v, 2)::INTEGER,
            1
        );
    END IF;

    IF v ~ '^[A-Za-z]{3}-[0-9]{4}$' THEN

        y := RIGHT(v, 4)::INTEGER;

        m := CASE UPPER(LEFT(v, 3))
            WHEN 'JAN' THEN 1
            WHEN 'FEB' THEN 2
            WHEN 'MAR' THEN 3
            WHEN 'APR' THEN 4
            WHEN 'MAY' THEN 5
            WHEN 'JUN' THEN 6
            WHEN 'JUL' THEN 7
            WHEN 'AUG' THEN 8
            WHEN 'SEP' THEN 9
            WHEN 'OCT' THEN 10
            WHEN 'NOV' THEN 11
            WHEN 'DEC' THEN 12
            ELSE NULL
        END;

        IF m IS NULL THEN
            RETURN NULL;
        END IF;

        RETURN make_date(y, m, 1);
    END IF;

    IF v ~ '^[0-9]{1,2}/[0-9]{4}$' THEN
        RETURN make_date(
            SPLIT_PART(v, '/', 2)::INTEGER,
            SPLIT_PART(v, '/', 1)::INTEGER,
            1
        );
    END IF;

    IF v ~ '^[0-9]{1,2}-[0-9]{4}$' THEN
        RETURN make_date(
            SPLIT_PART(v, '-', 2)::INTEGER,
            SPLIT_PART(v, '-', 1)::INTEGER,
            1
        );
    END IF;

    RETURN NULL;

EXCEPTION WHEN OTHERS THEN
    RETURN NULL;
END;
$$;

CREATE OR REPLACE FUNCTION warehouse.try_term_months(p_value TEXT)
RETURNS SMALLINT
LANGUAGE plpgsql
IMMUTABLE
PARALLEL SAFE
AS $$
DECLARE
    v TEXT;
BEGIN
    v := SUBSTRING(COALESCE(p_value, '') FROM '([0-9]{1,3})');

    IF v IS NULL THEN
        RETURN NULL;
    END IF;

    RETURN v::SMALLINT;

EXCEPTION WHEN OTHERS THEN
    RETURN NULL;
END;
$$;

CREATE OR REPLACE FUNCTION warehouse.income_band(p_value NUMERIC)
RETURNS TEXT
LANGUAGE SQL
IMMUTABLE
PARALLEL SAFE
AS $$
    SELECT CASE
        WHEN p_value IS NULL THEN '(Missing/invalid)'
        WHEN p_value < 25000 THEN '<25k'
        WHEN p_value < 50000 THEN '25k-50k'
        WHEN p_value < 75000 THEN '50k-75k'
        WHEN p_value < 100000 THEN '75k-100k'
        WHEN p_value < 150000 THEN '100k-150k'
        ELSE '150k+'
    END;
$$;

CREATE OR REPLACE FUNCTION warehouse.dti_band(p_value NUMERIC)
RETURNS TEXT
LANGUAGE SQL
IMMUTABLE
PARALLEL SAFE
AS $$
    SELECT CASE
        WHEN p_value IS NULL OR p_value < 0 OR p_value > 100.000001
            THEN '(Missing/invalid)'
        WHEN p_value < 10 THEN '0-10%'
        WHEN p_value < 20 THEN '10-20%'
        WHEN p_value < 30 THEN '20-30%'
        WHEN p_value < 40 THEN '30-40%'
        ELSE '40-100%'
    END;
$$;

CREATE OR REPLACE FUNCTION warehouse.fico_band(p_value NUMERIC)
RETURNS TEXT
LANGUAGE SQL
IMMUTABLE
PARALLEL SAFE
AS $$
    SELECT CASE
        WHEN p_value IS NULL OR p_value < 300 OR p_value > 850
            THEN '(Missing/invalid)'
        WHEN p_value < 580 THEN '<580'
        WHEN p_value < 620 THEN '580-619'
        WHEN p_value < 660 THEN '620-659'
        WHEN p_value < 700 THEN '660-699'
        WHEN p_value < 740 THEN '700-739'
        WHEN p_value < 780 THEN '740-779'
        ELSE '780+'
    END;
$$;

CREATE OR REPLACE VIEW staging.vw_typed_loan_source AS
SELECT
    NULLIF(BTRIM(id), '') AS loan_id,

    warehouse.try_date(issue_d) AS issue_date,

    COALESCE(NULLIF(BTRIM(term), ''), '(Missing)') AS term_label,
    warehouse.try_term_months(term) AS term_months,

    COALESCE(NULLIF(BTRIM(grade), ''), '(Missing)') AS grade_code,
    COALESCE(NULLIF(BTRIM(sub_grade), ''), '(Missing)') AS subgrade_code,
    COALESCE(NULLIF(BTRIM(purpose), ''), '(Missing)') AS purpose_name,
    COALESCE(NULLIF(BTRIM(addr_state), ''), '(Missing)') AS state_code,

    warehouse.try_numeric(loan_amnt) AS requested_amount,
    warehouse.try_numeric(funded_amnt) AS funded_amount,
    warehouse.try_numeric(funded_amnt_inv) AS investor_funded_amount,
    warehouse.try_numeric(int_rate) AS interest_rate_pct,
    warehouse.try_numeric(installment) AS installment_amount,
    warehouse.try_numeric(annual_inc) AS annual_income,
    warehouse.try_numeric(dti) AS dti_pct,

    warehouse.try_numeric(fico_range_low) AS fico_range_low,
    warehouse.try_numeric(fico_range_high) AS fico_range_high,

    COALESCE(
        warehouse.try_numeric(p2_fico_midpoint),
        (
            warehouse.try_numeric(fico_range_low)
            + warehouse.try_numeric(fico_range_high)
        ) / 2
    ) AS fico_midpoint,

    COALESCE(NULLIF(BTRIM(loan_status), ''), '(Missing)') AS loan_status,

    warehouse.try_numeric(total_pymnt) AS total_payment,
    warehouse.try_numeric(total_pymnt_inv) AS investor_total_payment,
    warehouse.try_numeric(total_rec_prncp) AS principal_received,
    warehouse.try_numeric(total_rec_int) AS interest_received,
    warehouse.try_numeric(total_rec_late_fee) AS late_fees_received,
    warehouse.try_numeric(recoveries) AS recoveries,
    warehouse.try_numeric(collection_recovery_fee) AS collection_recovery_fee,
    warehouse.try_numeric(out_prncp) AS outstanding_principal,
    warehouse.try_numeric(out_prncp_inv) AS investor_outstanding_principal,

    warehouse.try_date(last_pymnt_d) AS last_payment_date,
    warehouse.try_numeric(last_pymnt_amnt) AS last_payment_amount,
    warehouse.try_date(next_pymnt_d) AS next_payment_date,
    warehouse.try_date(last_credit_pull_d) AS last_credit_pull_date,

    warehouse.try_numeric(p2_credit_history_months_at_issue)
        AS credit_history_months_at_issue,

    warehouse.try_numeric(p2_loan_to_household_income_ratio)
        AS loan_to_household_income_ratio,

    warehouse.try_numeric(p2_household_annual_income_validated)
        AS household_annual_income,

    warehouse.try_numeric(p2_household_dti_validated_pct)
        AS household_dti_pct,

    COALESCE(
        warehouse.try_smallint(issue_year),
        EXTRACT(YEAR FROM warehouse.try_date(issue_d))::SMALLINT
    ) AS issue_year,

    COALESCE(
        warehouse.try_date(issue_month),
        DATE_TRUNC('month', warehouse.try_date(issue_d))::DATE
    ) AS issue_month,

    warehouse.income_band(
        warehouse.try_numeric(annual_inc)
    ) AS income_band_code,

    warehouse.dti_band(
        warehouse.try_numeric(dti)
    ) AS dti_band_code,

    warehouse.fico_band(
        COALESCE(
            warehouse.try_numeric(p2_fico_midpoint),
            (
                warehouse.try_numeric(fico_range_low)
                + warehouse.try_numeric(fico_range_high)
            ) / 2
        )
    ) AS fico_band_code

FROM staging.loan_source;