# Phase 4 Data Model

## Fact

warehouse.fact_loan_snapshot

Grain: one record per unique loan in the supplied historical dataset snapshot.

## Dimensions

- dim_date: calendar attributes.
- dim_loan_grade: grade and subgrade.
- dim_loan_purpose: purpose category.
- dim_state: US state code.
- dim_loan_term: term label and month count.
- dim_loan_status: source loan status.
- dim_income_band: annual income grouping.
- dim_dti_band: DTI grouping.
- dim_fico_band: FICO midpoint grouping.
- dim_borrower_segment: unique combination of income, DTI and FICO bands.

## No inferred customer key

The 37-column Phase 3 extract does not supply a stable member/customer identifier. The loan ID is not treated as a customer ID.

## Date conventions

Month-only source dates are represented by the first day of their month. Missing or invalid dates remain NULL.

## Measures

Requested and funded principal, investor-funded principal, installment, annual income, DTI, FICO, payments, principal received, interest received, recoveries, fees, outstanding principal and engineered borrower-profile attributes.