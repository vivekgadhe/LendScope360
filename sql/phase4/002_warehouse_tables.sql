CREATE TABLE IF NOT EXISTS warehouse.dim_date (
    date_key INTEGER PRIMARY KEY,
    full_date DATE NOT NULL UNIQUE,
    calendar_year SMALLINT NOT NULL,
    calendar_quarter SMALLINT NOT NULL,
    calendar_month SMALLINT NOT NULL,
    month_name TEXT NOT NULL,
    day_of_month SMALLINT NOT NULL,
    day_of_week TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS warehouse.dim_loan_grade (
    loan_grade_key INTEGER GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    grade_code TEXT NOT NULL,
    subgrade_code TEXT NOT NULL,
    UNIQUE (grade_code, subgrade_code)
);

CREATE TABLE IF NOT EXISTS warehouse.dim_loan_purpose (
    purpose_key INTEGER GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    purpose_name TEXT NOT NULL UNIQUE
);

CREATE TABLE IF NOT EXISTS warehouse.dim_state (
    state_key INTEGER GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    state_code TEXT NOT NULL UNIQUE
);

CREATE TABLE IF NOT EXISTS warehouse.dim_loan_term (
    term_key INTEGER GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    term_label TEXT NOT NULL UNIQUE,
    term_months SMALLINT
);

CREATE TABLE IF NOT EXISTS warehouse.dim_loan_status (
    loan_status_key INTEGER GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    status_name TEXT NOT NULL UNIQUE
);

CREATE TABLE IF NOT EXISTS warehouse.dim_income_band (
    income_band_key INTEGER GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    band_code TEXT NOT NULL UNIQUE,
    sort_order SMALLINT NOT NULL
);

CREATE TABLE IF NOT EXISTS warehouse.dim_dti_band (
    dti_band_key INTEGER GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    band_code TEXT NOT NULL UNIQUE,
    sort_order SMALLINT NOT NULL
);

CREATE TABLE IF NOT EXISTS warehouse.dim_fico_band (
    fico_band_key INTEGER GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    band_code TEXT NOT NULL UNIQUE,
    sort_order SMALLINT NOT NULL
);

CREATE TABLE IF NOT EXISTS warehouse.dim_borrower_segment (
    borrower_segment_key BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,

    income_band_key INTEGER NOT NULL
        REFERENCES warehouse.dim_income_band(income_band_key),

    dti_band_key INTEGER NOT NULL
        REFERENCES warehouse.dim_dti_band(dti_band_key),

    fico_band_key INTEGER NOT NULL
        REFERENCES warehouse.dim_fico_band(fico_band_key),

    UNIQUE (income_band_key, dti_band_key, fico_band_key)
);

CREATE TABLE IF NOT EXISTS warehouse.fact_loan_snapshot (
    loan_sk BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    loan_id TEXT NOT NULL UNIQUE,

    issue_date DATE,
    issue_date_key INTEGER REFERENCES warehouse.dim_date(date_key),
    issue_year SMALLINT,
    issue_month DATE,

    last_payment_date DATE,
    last_payment_date_key INTEGER REFERENCES warehouse.dim_date(date_key),

    next_payment_date DATE,
    next_payment_date_key INTEGER REFERENCES warehouse.dim_date(date_key),

    last_credit_pull_date DATE,
    last_credit_pull_date_key INTEGER REFERENCES warehouse.dim_date(date_key),

    loan_grade_key INTEGER REFERENCES warehouse.dim_loan_grade(loan_grade_key),
    purpose_key INTEGER REFERENCES warehouse.dim_loan_purpose(purpose_key),
    state_key INTEGER REFERENCES warehouse.dim_state(state_key),
    term_key INTEGER REFERENCES warehouse.dim_loan_term(term_key),
    loan_status_key INTEGER REFERENCES warehouse.dim_loan_status(loan_status_key),

    income_band_key INTEGER REFERENCES warehouse.dim_income_band(income_band_key),
    dti_band_key INTEGER REFERENCES warehouse.dim_dti_band(dti_band_key),
    fico_band_key INTEGER REFERENCES warehouse.dim_fico_band(fico_band_key),

    borrower_segment_key BIGINT
        REFERENCES warehouse.dim_borrower_segment(borrower_segment_key),

    requested_amount NUMERIC(20,2),
    funded_amount NUMERIC(20,2),
    investor_funded_amount NUMERIC(20,2),

    interest_rate_pct NUMERIC(12,6),
    installment_amount NUMERIC(20,4),
    annual_income NUMERIC(20,2),
    dti_pct NUMERIC(12,6),

    fico_range_low NUMERIC(8,2),
    fico_range_high NUMERIC(8,2),
    fico_midpoint NUMERIC(8,2),

    total_payment NUMERIC(20,2),
    investor_total_payment NUMERIC(20,2),
    principal_received NUMERIC(20,2),
    interest_received NUMERIC(20,2),
    late_fees_received NUMERIC(20,2),
    recoveries NUMERIC(20,2),
    collection_recovery_fee NUMERIC(20,2),

    outstanding_principal NUMERIC(20,2),
    investor_outstanding_principal NUMERIC(20,2),
    last_payment_amount NUMERIC(20,2),

    credit_history_months_at_issue NUMERIC(12,2),
    loan_to_household_income_ratio NUMERIC(18,8),
    household_annual_income NUMERIC(20,2),
    household_dti_pct NUMERIC(12,6),

    loaded_at TIMESTAMPTZ NOT NULL DEFAULT now()
);