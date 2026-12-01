CREATE INDEX IF NOT EXISTS ix_staging_loan_source_id
ON staging.loan_source(id);

CREATE INDEX IF NOT EXISTS ix_fact_issue_date_key
ON warehouse.fact_loan_snapshot(issue_date_key);

CREATE INDEX IF NOT EXISTS ix_fact_grade_key
ON warehouse.fact_loan_snapshot(loan_grade_key);

CREATE INDEX IF NOT EXISTS ix_fact_status_key
ON warehouse.fact_loan_snapshot(loan_status_key);

CREATE INDEX IF NOT EXISTS ix_fact_state_key
ON warehouse.fact_loan_snapshot(state_key);

CREATE INDEX IF NOT EXISTS ix_fact_purpose_key
ON warehouse.fact_loan_snapshot(purpose_key);

CREATE INDEX IF NOT EXISTS ix_fact_term_key
ON warehouse.fact_loan_snapshot(term_key);

CREATE INDEX IF NOT EXISTS ix_fact_income_band
ON warehouse.fact_loan_snapshot(income_band_key);

CREATE INDEX IF NOT EXISTS ix_fact_dti_band
ON warehouse.fact_loan_snapshot(dti_band_key);

CREATE INDEX IF NOT EXISTS ix_fact_fico_band
ON warehouse.fact_loan_snapshot(fico_band_key);

CREATE INDEX IF NOT EXISTS ix_fact_issue_year_month
ON warehouse.fact_loan_snapshot(issue_year, issue_month);

ANALYZE staging.loan_source;
ANALYZE warehouse.fact_loan_snapshot;

ANALYZE warehouse.dim_date;
ANALYZE warehouse.dim_loan_grade;
ANALYZE warehouse.dim_loan_purpose;
ANALYZE warehouse.dim_state;
ANALYZE warehouse.dim_loan_term;
ANALYZE warehouse.dim_loan_status;