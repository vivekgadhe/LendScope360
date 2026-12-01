
# LendScope 360 - Phase 5 Model Evaluation

## Project scope

Historical loan outcome classification using application-time and
loan-origination-time information.

This model does not estimate a fixed-horizon regulatory probability of
default and is not an expected-credit-loss calculation.

## Dataset

- Dataset: `accepted_loans_phase2_features.csv.gz`
- Records scanned: 2,260,701
- Resolved records: 1,348,099
- Unresolved records excluded: 912,602
- Predictor count: 36
- Numeric predictors: 31
- Categorical predictors: 5

## Target definition

- Fully Paid = 0
- Does not meet credit policy - Fully Paid = 0
- Charged Off = 1
- Does not meet credit policy - Charged Off = 1
- Default = 1
- Current, late, grace-period and other unresolved outcomes are excluded.

## Chronological splitting

- Training end: 2015-06
- Validation end: 2017-02
- Test end: 2018-12

The test cohort was not used for hyperparameter tuning, model selection,
calibration or threshold selection.

## Models

- Logistic Regression
- Random Forest
- Gradient Boosting

Hyperparameter selection used validation PR-AUC.

## Champion model

- Selected family: Gradient Boosting
- Calibrated probability threshold: 0.18528
- Calibration: Platt scaling using an independent training-period holdout.

## Final test metrics

| Metric | Value |
|---|---:|
| ROC-AUC | 0.69963 |
| PR-AUC | 0.36338 |
| Accuracy | 0.66480 |
| Precision | 0.33556 |
| Recall | 0.61294 |
| F1 | 0.43369 |
| Brier score | 0.15371 |
| Log loss | 0.47648 |

## Feature importance

                                         feature  importance
                        p2_subgrade_risk_ordinal    0.498006
                                  p2_term_months    0.133912
                           p2_grade_risk_ordinal    0.110834
                       p2_int_rate_validated_pct    0.057651
               p2_loan_to_household_income_ratio    0.047664
            p2_household_annual_income_validated    0.018426
                                  home_ownership    0.013639
                            p2_dti_validated_pct    0.013478
                                  home_ownership    0.012132
                  p2_household_dti_validated_pct    0.012057
                                        open_acc    0.010759
                               p2_log_annual_inc    0.007813
                         p2_emp_length_years_est    0.007248
p2_installment_to_household_monthly_income_ratio    0.007065
                  p2_open_to_total_account_ratio    0.006603

## Leakage safeguards

- Loan status is the target only.
- Issue date is used only for chronological splitting.
- Identifiers are excluded.
- Payment and recovery fields are excluded.
- Hardship, settlement and servicing fields are excluded.
- Timing-unconfirmed follow-up features are excluded.
- FICO engineered features remain excluded pending lineage review.
- Geographic state is excluded from the baseline model.
- Quality flags and duplicate identifiers are excluded.

## Interpretation limitations

1. Only resolved historical loans are modelled.
2. Unresolved recent vintages are excluded from the target cohort.
3. Historical outcome labels reflect the observed snapshot, not a fixed
   common performance horizon.
4. Resolution selection can create vintage and maturity bias.
5. Sampling is used for local model execution; the natural class prevalence
   is retained within each sampled split.
6. This is a research and portfolio-analytics model, not a lending approval
   recommendation or regulatory risk estimate.

## Artifacts

- `models/phase5/logistic_regression.joblib`
- `models/phase5/random_forest.joblib`
- `models/phase5/gradient_boosting.joblib`
- `models/phase5/champion_calibrated.joblib`
- `reports/phase5/model_comparison.csv`
- `reports/phase5/hyperparameter_tuning_results.csv`
- `reports/phase5/feature_importance.csv`
- `reports/phase5/leakage_audit.csv`
- `reports/phase5/calibration_curve.csv`
- `reports/phase5/confusion_matrix.csv`
- `reports/phase5/plots/`
