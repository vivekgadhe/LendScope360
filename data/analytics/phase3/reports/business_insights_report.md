# LendScope 360 — Phase 3 Business Insights

## Dataset scope

- Records analyzed: 2,260,701
- Source columns: 194
- Origination years: 2007 to 2018
- Financial currency: USD.

## Portfolio KPIs

- Loan records: 2,260,701
- Total requested: $34,016,115,925.00
- Total funded: $34,004,208,600.00
- Average requested loan: $15,046.93
- Average funded loan: $15,041.66
- Arithmetic average interest rate: 13.0928%
- Fully Paid: 1,076,751
- Charged Off: 268,559
- Resolved loans: 1,345,310
- Resolved-cohort default rate: 19.9626%

## Observed descriptive findings

- Highest funded-volume state: CA.
- Most frequent non-missing loan purpose: debt_consolidation.

### Loan status distribution

- Fully Paid: 1,076,751
- Current: 878,317
- Charged Off: 268,559
- Late (31-120 days): 21,467
- In Grace Period: 8,436
- Late (16-30 days): 4,349
- Does not meet the credit policy. Status:Fully Paid: 1,988
- Does not meet the credit policy. Status:Charged Off: 761
- Default: 40
- (Missing): 33

## Interpretation safeguards

- Resolved-cohort default rate is Charged Off divided by Fully Paid plus Charged Off.
- Current, late, grace-period and other unresolved loans are excluded from this denominator.
- Recent vintages may not have fully matured.
- Payment and recovery values are historical snapshot measures.
- Recovery amount is not a complete LGD measure.
- Accepted-only data does not provide an approval-rate denominator.
- No NPA/90+ DPD claim is made without supported delinquency history.
- No ECL is calculated without defensible PD, LGD, EAD and horizon assumptions.
- Quantiles and histograms use bounded samples; exact sums, counts, means, minima and maxima use the complete dataset.
- Descriptive relationships do not establish causation.