# LendScope 360 — Phase 6 Portfolio Intelligence

## Scoring population

- Loan records: 2,260,701
- Model version: phase5-complete-gradient-boosting-calibrated
- Scoring run ID: a2e91c40-6579-4ce7-9b93-644d705b3c51

## Risk segmentation

- Low/Medium cutoff: 0.14256350
- Medium/High cutoff: 0.29325698
- Threshold derivation: Exhaustive two-cutoff search over validation-score quantiles. Select the partition maximizing weighted between-band variance in observed historical default rates.
- Independent test status: validated_on_independent_test

### Validation observed default rates

| Risk band | Observed default rate |
|---|---:|
| Low | 10.947% |
| Medium | 26.378% |
| High | 45.950% |

## Independent test validation

Independent test cohort confirms increasing observed default rates and minimum support.

## Portfolio exposure

Original funded principal is used as the exposure measure. Probability-weighted funded principal is a modelled analytical measure, not EAD or expected credit loss.

## Portfolio dimensions

- Risk distribution by loan grade
- Risk distribution by loan purpose
- Risk distribution by geography
- Predicted versus historical outcomes by cohort and risk band

## Outcome treatment

Unresolved loans are scored but excluded from historical default-rate denominators. Actual observed outcomes are preserved separately from predicted probabilities.

## Generated data products

- `data/analytics/phase6/portfolio_risk_summary.csv`
- `data/analytics/phase6/risk_distribution_by_grade.csv`
- `data/analytics/phase6/risk_distribution_by_purpose.csv`
- `data/analytics/phase6/risk_distribution_by_geography.csv`
- `data/analytics/phase6/predicted_vs_historical_outcomes.csv`

- `data/analytics/phase6/portfolio_risk_summary.csv`
- `data/processed/phase6/loan_level_risk_scores_segmented.csv.gz`
- `reports/phase6/phase6_risk_band_thresholds.json`

## Limitations

This is a historical resolved-loan outcome probability estimate, not a fixed-horizon regulatory PD. Risk band thresholds are derived from the validation cohort and independently assessed on the later test cohort. A failed test ordering check must be treated as unvalidated, not silently overridden.