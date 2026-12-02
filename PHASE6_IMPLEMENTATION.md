# LendScope 360 — Phase 6
## Credit Risk Scoring & Portfolio Intelligence

- **Status:** Completed and verified
- **Branch:** phase6-batch-scoring-risk-analytics
- **Scoring model:** Gradient Boosting
**Scoring run:** a2e91c40-6579-4ce7-9b93-644d705b3c51

---

## 1. Objective

Convert the Phase 5 calibrated credit-risk classifier into a reusable
batch scoring and portfolio intelligence data product.

## 2. Batch scoring

- Source: Phase 2 engineered dataset
- Records scored: 2,260,701
- Resolved outcomes: 1,348,099
- Unresolved outcomes: 912,602
- Mean predicted historical default-outcome probability:
  17.5246%
- Model version: phase5-complete-gradient-boosting-calibrated
- SHA-256: 326ea8c39f4ee143ad224bd0a9b618b4f7a4bb8314af0f67bfddd597f4878434

All records were scored in chunks. The original source data was not modified.

## 3. Probability interpretation

The model provides a historical resolved-loan outcome probability estimate
based on the Phase 5 target definition.

It is not a fixed-horizon regulatory probability of default and is not an
expected-credit-loss estimate.

## 4. Risk segmentation

Thresholds were selected from resolved validation-period outcomes using an
exhaustive candidate cutoff search and a documented minimum validation
band share of 10%.

- Low/Medium threshold: 0.14256350
- Medium/High threshold: 0.29325698

| Risk band | Validation default rate | Independent test default rate |
|---|---:|---:|
| Low | 10.947% | 10.713% |
| Medium | 26.378% | 25.881% |
| High | 45.950% | 40.938% |

Independent test validation:
**validated_on_independent_test**

The test cohort was not used to derive thresholds.

## 5. Portfolio analytics

Generated summaries include:

- Risk distribution by loan grade
- Risk distribution by loan purpose
- Risk distribution by geography
- Portfolio risk-band distribution
- Predicted versus historical outcomes by cohort and risk band

Geography is used only for aggregate reporting and is not a model predictor.

## 6. Exposure definitions

- Funded principal: original funded loan principal.
- Probability-weighted funded principal: funded principal multiplied
  by estimated historical default-outcome probability.

The probability-weighted measure is an analytical indicator, not EAD,
expected credit loss or current outstanding balance.

## 7. PostgreSQL integration

- **Database:** `lendscope_warehouse`
PostgreSQL version: `16.15`
Schema: `model_risk`

| Table | Purpose |
|---|---|
| `scoring_runs` | Model, artifact and scoring-run metadata |
| `loan_risk_scores` | Loan-level probabilities and risk bands |
| `portfolio_aggregates` | Portfolio analytics by dimension |

- Loan rows loaded: 2,260,701
- Aggregate rows loaded: 229
- Loan reconciliation: True
- Aggregate reconciliation: True

## 8. Model governance and traceability

Each score carries the scoring run identifier, model version,
model family, scoring timestamp and SHA-256 model artifact hash.

Unresolved loans are scored but remain unlabelled for historical
outcome evaluation.

## 9. Generated outputs

### Loan-level data products

- `data/processed/phase6/loan_level_risk_scores.csv.gz`
- `data/processed/phase6/loan_level_risk_scores_segmented.csv.gz`

These large generated files are reproducible and are not committed to Git.
The scored rows are persisted in PostgreSQL.

### Analytics

- `data/analytics/phase6/portfolio_risk_summary.csv`
- `data/analytics/phase6/risk_distribution_by_grade.csv`
- `data/analytics/phase6/risk_distribution_by_purpose.csv`
- `data/analytics/phase6/risk_distribution_by_geography.csv`
- `data/analytics/phase6/predicted_vs_historical_outcomes.csv`

### Reports

- `reports/phase6/phase6_preflight.json`
- `reports/phase6/phase6_scoring_summary.json`
- `reports/phase6/phase6_risk_band_thresholds.json`
- `reports/phase6/phase6_portfolio_intelligence.json`
- `reports/phase6/phase6_portfolio_intelligence_report.md`
- `reports/phase6/phase6_sql_export_summary.json`
- `reports/phase6/phase6_verification.json`

## 10. Limitations

This product uses historical resolved-loan outcomes. Recent unresolved
vintages are not treated as observed defaults or non-defaults.

The risk segments are empirically validated on the available later test
cohort but may change with new vintages, data distributions or model
versions.

Geographic aggregate comparisons do not establish fairness. Further
stability, bias, governance and operational monitoring are necessary
before production lending use.

---

**Phase 6 status: COMPLETED**
