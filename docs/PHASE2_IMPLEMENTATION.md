
# LendScope 360 — Phase 2

## Advanced Data Cleaning & Financial Feature Engineering

### Input

The Phase 1 validated dataset:

`data/processed/accepted_loans_cleaned.csv.gz`

### Main output

`data/processed/phase2/accepted_loans_phase2_features.csv.gz`

### Reports

- data_dictionary.csv
- feature_lineage.csv
- feature_eligibility.csv
- data_quality_summary.csv
- feature_quality_summary.csv
- cleaning_decision_log.csv
- duplicate_id_review.csv
- phase2_summary.json
- phase2_report.md

### Cleaning policy

The project preserves the original source fields.

It creates validated companion features for loan amount, funded amount,
annual income, interest rate, DTI, revolving utilization and FICO.

It does not perform blanket imputation, automatic row deletion or automatic
outlier clipping.

Duplicate loan identifiers are retained and flagged for investigation.

### Feature engineering

Generated features cover:

- Loan term
- Employment length
- LendingClub grade and subgrade
- Issue year/month
- Credit history duration at issue
- FICO midpoint and range width
- Validated financial measures
- Joint application and household income
- Loan-to-income ratio
- Installment-to-household-monthly-income ratio
- Funded-to-requested ratio
- Log-transformed loan amount and income
- Revolving balance-to-income ratio
- Open-to-total-account ratio
- Delinquency and public-record indicators

Employment length uses an explicitly documented estimate:
less than one year is encoded as 0.5 years, and ten-plus years as 10 years.

### Leakage prevention

The eligibility report distinguishes:

- Application candidates
- Issuance-only variables
- Outcome fields
- Post-origination servicing fields
- Free-text or high-cardinality fields
- Fields requiring point-in-time confirmation

Loan status is never a predictor.

Post-origination payments, recoveries, collection, hardship and settlement
fields are excluded.

Fields with uncertain timing are not automatically eligible.

### Limitations

The feature-eligibility classifications are conservative project policies.
Confirm them against the precise observation date and modelling decision point
before using them in a predictive model.

Source descriptions not embedded in this implementation are marked for
data-dictionary confirmation rather than guessed.

No expected credit loss, approval rate or NPA metric is fabricated.
