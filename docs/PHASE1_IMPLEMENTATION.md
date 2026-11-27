# LendScope 360 – Phase 1 Implementation

## Components

- Chunked CSV/GZIP ingestion
- Source header validation
- Missing-value profiling
- Numeric profiling
- Bounded categorical cardinality
- Duplicate row fingerprint tracking
- Duplicate loan ID tracking
- Financial-domain validation
- Approximate IQR outlier diagnostics
- Conservative preprocessing
- Atomic output replacement
- Row-count reconciliation
- Automated tests

## Safety policies

1. Raw data is never overwritten.
2. Missing values are not blanket-imputed.
3. Outliers are not automatically deleted.
4. DTI and utilization boundary values are flagged for review.
5. Accepted-only loans do not support an approval-rate denominator.
6. Payment and terminal-outcome fields are not origination-time predictors.

## Duplicate method

Full-row duplicates are identified through pandas 64-bit row fingerprints stored in SQLite. This has a very small but non-zero hash collision risk.

Loan ID duplicates are tracked independently.

## Outlier method

A bounded reservoir sample is used to estimate quartiles and Tukey fences. Results are approximate sample diagnostics, not exact population quantiles.

## Data outputs

- dataset_summary.json
- column_profile.csv
- missing_values.csv
- duplicate_summary.json
- duplicate_loan_ids.csv
- validation_issues.csv
- outlier_diagnostics.csv
- dtype_consistency.csv
- audit_report.md
