# LendScope 360 — Phase 4

## SQL Data Warehouse & Analytics Layer

Technology: PostgreSQL 16, Python, psycopg 3 and SQL.

## Architecture

The warehouse uses three schemas:

- staging: raw CSV and Phase 3 reconciliation snapshots.
- warehouse: dimensions and loan fact.
- analytics: business metric views.

## Warehouse grain

One record per unique loan ID in the Phase 3 historical source snapshot.

This is not a periodic monthly snapshot fact table.

## ETL

1. Validate the 37-column source contract.
2. Create schemas, staging tables and helper functions.
3. Stream the GZIP CSV using PostgreSQL COPY.
4. Reject missing and duplicate loan IDs.
5. Load Phase 3 KPI and aggregate snapshots.
6. Populate dimensions.
7. Populate the loan fact table.
8. Create analytical views and indexes.
9. Reconcile SQL metrics to Python outputs.

## Tables

Staging:
- staging.loan_source
- staging.phase3_aggregate_snapshot
- staging.phase3_kpi_snapshot

Dimensions:
- warehouse.dim_date
- warehouse.dim_loan_grade
- warehouse.dim_loan_purpose
- warehouse.dim_state
- warehouse.dim_loan_term
- warehouse.dim_loan_status
- warehouse.dim_income_band
- warehouse.dim_dti_band
- warehouse.dim_fico_band
- warehouse.dim_borrower_segment

Fact:
- warehouse.fact_loan_snapshot

## Analytical views

- vw_portfolio_overview
- vw_loan_status_distribution
- vw_grade_performance
- vw_subgrade_performance
- vw_purpose_performance
- vw_state_performance
- vw_term_performance
- vw_vintage_performance
- vw_monthly_origination_trends
- vw_income_band_performance
- vw_dti_band_performance
- vw_fico_band_performance
- vw_borrower_segment_performance
- vw_pricing_by_grade
- vw_python_kpi_reconciliation

## Metric rules

Resolved cohort default rate:

Charged Off / (Fully Paid + Charged Off) * 100.

Unresolved statuses are excluded.

The arithmetic interest average is retained for Phase 3 reconciliation. A separate funded-amount-weighted interest rate is provided.

Monetary reconciliation tolerance is USD 1.00 to account for floating-point accumulation in the Phase 3 Pandas outputs. Rate tolerance is 0.0001. Record counts must match exactly.

## Customer identity limitation

The Phase 3 curated fact contains a loan identifier, but no stable borrower/member identifier.

The borrower segment dimension is a financial profile segment based on income, DTI and FICO. It is not a customer dimension and does not establish repeat-borrower relationships.

## Interpretation safeguards

- Recent vintages may be immature.
- Payment and recovery values are historical snapshot measurements.
- Recovery values are not a complete LGD measure.
- No unsupported approval-rate, NPA/90+ DPD or ECL metric is introduced.
- Descriptive relationships do not establish causation.

## Database

Container: lendscope360-phase4-db

Port: 5434

Database: lendscope_warehouse

User: lendscope_user

Volume: lendscope360_phase4_pgdata

Credentials are stored in .env.phase4 and must not be committed.