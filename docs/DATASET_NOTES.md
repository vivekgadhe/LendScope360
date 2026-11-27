# Dataset Notes

Expected accepted-loan source: `accepted_2007_to_2018Q4.csv.gz`.

The source is historical US Lending Club data. Confirm row count, schema, date range, status values and metric definitions by profiling the actual uploaded file. Potential columns include loan amount, funded amount, interest rate, installment, grade, income, DTI, issue date, loan status, purpose, state, FICO ranges, payments and recoveries; verify availability before use.

A rejected-loan file can be audited separately for application/rejection analysis. Do not assume it contains every application funnel stage or link it without a defensible key and schema.
