# LendScope 360 — Phase 3

## Exploratory Data Analysis & Financial Portfolio Analytics

Input:
`data/processed/phase2/accepted_loans_phase2_features.csv.gz`

Output:
`data/analytics/phase3/`

### Main deliverables

- Portfolio KPI calculations.
- Loan-level SQL fact table.
- Grade and subgrade analysis.
- Purpose and state analysis.
- Loan-term analysis.
- Full loan-status distribution.
- Historical payment and recovery analysis.
- Vintage and origination-year analysis.
- Borrower annual income and DTI bands.
- Four editable Jupyter notebooks.
- Matplotlib charts.
- Business insights report.
- SQL-ready grouped tables.

### KPI methodology

Resolved-cohort default rate:

Charged Off / (Fully Paid + Charged Off).

Unresolved loans are excluded from the denominator.

Interest rate average is arithmetic, not balance-weighted.

Funded amount represents funded principal, not current principal balance.

### Interpretation safeguards

Recent vintages may be immature. Their resolved-cohort rates must not be treated as final lifetime default rates.

Payment and recovery values represent the historical data snapshot.

Accepted-only loans do not provide an approval-rate denominator.

No unsupported NPA, 90+ DPD or ECL metrics are calculated.

Exact totals, counts, means, minima and maxima use all records. Quantiles and histograms are approximate sample statistics.
