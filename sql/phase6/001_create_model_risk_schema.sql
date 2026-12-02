CREATE SCHEMA IF NOT EXISTS model_risk;

CREATE TABLE IF NOT EXISTS model_risk.scoring_runs (
    scoring_run_id UUID PRIMARY KEY,
    scored_at_utc TIMESTAMPTZ NOT NULL,
    model_version TEXT NOT NULL,
    model_family TEXT NOT NULL,
    model_artifact TEXT NOT NULL,
    model_artifact_sha256 CHAR(64) NOT NULL,
    model_decision_threshold DOUBLE PRECISION NOT NULL,
    target_definition TEXT NOT NULL,
    probability_interpretation TEXT NOT NULL,
    source_dataset TEXT NOT NULL,
    rows_scored BIGINT NOT NULL,
    resolved_rows BIGINT NOT NULL,
    unresolved_rows BIGINT NOT NULL,
    risk_band_status TEXT NOT NULL,
    lower_risk_threshold DOUBLE PRECISION NOT NULL,
    upper_risk_threshold DOUBLE PRECISION NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS model_risk.loan_risk_scores (
    score_row_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    loan_id TEXT,
    issue_d TEXT,
    grade TEXT,
    purpose TEXT,
    addr_state TEXT,
    funded_amnt NUMERIC(18,2),
    actual_loan_status TEXT,
    observed_default_outcome DOUBLE PRECISION,
    outcome_resolved BOOLEAN NOT NULL,
    predicted_default_probability DOUBLE PRECISION NOT NULL,
    predicted_non_default_probability DOUBLE PRECISION NOT NULL,
    predicted_default_at_model_threshold BOOLEAN NOT NULL,
    model_decision_threshold DOUBLE PRECISION NOT NULL,
    scoring_run_id UUID NOT NULL
        REFERENCES model_risk.scoring_runs(scoring_run_id)
        ON DELETE CASCADE,
    scored_at_utc TIMESTAMPTZ NOT NULL,
    model_version TEXT NOT NULL,
    model_family TEXT NOT NULL,
    model_artifact_sha256 CHAR(64) NOT NULL,
    risk_band TEXT NOT NULL,
    cohort_split TEXT NOT NULL,

    CONSTRAINT ck_model_risk_band
        CHECK (risk_band IN ('Low', 'Medium', 'High')),

    CONSTRAINT ck_model_probability
        CHECK (
            predicted_default_probability >= 0
            AND predicted_default_probability <= 1
        ),

    CONSTRAINT ck_model_non_default_probability
        CHECK (
            predicted_non_default_probability >= 0
            AND predicted_non_default_probability <= 1
        ),

    CONSTRAINT ck_observed_default_outcome
        CHECK (
            observed_default_outcome IS NULL
            OR observed_default_outcome IN (0, 1)
        )
);

CREATE INDEX IF NOT EXISTS ix_model_risk_run_band
    ON model_risk.loan_risk_scores(scoring_run_id, risk_band);

CREATE INDEX IF NOT EXISTS ix_model_risk_run_grade
    ON model_risk.loan_risk_scores(scoring_run_id, grade);

CREATE INDEX IF NOT EXISTS ix_model_risk_run_purpose
    ON model_risk.loan_risk_scores(scoring_run_id, purpose);

CREATE INDEX IF NOT EXISTS ix_model_risk_run_geography
    ON model_risk.loan_risk_scores(scoring_run_id, addr_state);

CREATE INDEX IF NOT EXISTS ix_model_risk_run_outcome
    ON model_risk.loan_risk_scores(scoring_run_id, outcome_resolved);

CREATE TABLE IF NOT EXISTS model_risk.portfolio_aggregates (
    scoring_run_id UUID NOT NULL
        REFERENCES model_risk.scoring_runs(scoring_run_id)
        ON DELETE CASCADE,
    aggregate_name TEXT NOT NULL,
    dimension_1 TEXT NOT NULL,
    dimension_2 TEXT NOT NULL DEFAULT '(All)',
    metrics JSONB NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),

    PRIMARY KEY (
        scoring_run_id,
        aggregate_name,
        dimension_1,
        dimension_2
    )
);

COMMENT ON SCHEMA model_risk IS
    'LendScope 360 model scoring and portfolio intelligence products.';

COMMENT ON TABLE model_risk.scoring_runs IS
    'Model version, artifact hash, scoring run and risk threshold metadata.';

COMMENT ON TABLE model_risk.loan_risk_scores IS
    'Loan-level historical default-outcome probability estimates and validated risk bands.';

COMMENT ON TABLE model_risk.portfolio_aggregates IS
    'Portfolio summaries by risk band, grade, purpose, geography and cohort.';
