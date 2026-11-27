# Initial Metric Definitions

| Metric | Initial rule | Limitation |
|---|---|---|
| Loan count | Count distinct loan IDs | Validate uniqueness of `id` |
| Funded amount | Sum of `funded_amnt` | Funded principal, not current balance |
| Average loan amount | Mean of `loan_amnt` | Document null handling |
| Resolved cohort | Terminal outcomes such as Fully Paid and Charged Off | Confirm actual status values |
| Default rate | Charged Off / resolved cohort | Exclude unresolved Current; document other statuses |
| Recovery amount | Sum of recoveries | Post-origination outcome |
| Approval rate | Not available from accepted-loan-only source | Requires application-level denominator |
| NPA / 90+ DPD | Not assumed available | Requires defensible delinquency history |
| Expected credit loss | PD × LGD × EAD | Requires defined horizon and defensible components |

Never use post-origination payment, recovery, collection or terminal-status fields as origination-time model predictors.
