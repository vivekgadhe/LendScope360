# LendScope 360 — Phase 5
## Credit Risk Prediction & Machine Learning

**Status:** Completed and verified  
**Branch:** phase5-credit-risk-modelling  
**Champion model:** Gradient Boosting

---

## 1. Objective

Build a historical loan-outcome classification system using
application-time and loan-origination-time information.

The implementation compares:

- Logistic Regression
- Random Forest
- Gradient Boosting

## 2. Dataset

- Source: Phase 2 engineered dataset
- Records scanned: 2,260,701
- Predictor count: 36
- Numeric predictors: 31
- Categorical predictors: 5

Only resolved loan outcomes are included in model training.

## 3. Target definition

| Loan status | Target |
|---|---:|
| Fully Paid | 0 |
| Does not meet credit policy - Fully Paid | 0 |
| Charged Off | 1 |
| Does not meet credit policy - Charged Off | 1 |
| Default | 1 |
| Unresolved statuses | Excluded |

## 4. Data splitting

Chronological split based on loan issue month:

- Training period ends: 2007-06 to 2015-06
- Validation period: 2015-07 to 2017-02
- Test period: 2017-03 to 2018-12

Hyperparameter selection uses validation PR-AUC.
The test dataset is reserved for final model evaluation.

## 5. Model comparison

The three model families were trained and compared.
Gradient Boosting achieved the highest validation PR-AUC
and was selected as the champion.

## 6. Champion test results

| Metric | Result |
|---|---:|
| ROC-AUC | 0.6996 |
| PR-AUC (Average Precision) | 0.3634 |
| Accuracy | 66.48% |
| Precision | 33.56% |
| Recall | 61.29% |
| F1-score | 0.4337 |
| Brier score | 0.1537 |
| Log loss | 0.4765 |

## 7. Calibration and threshold

The selected champion uses Platt probability calibration.
The decision threshold was selected using validation F1.

## 8. Leakage prevention

The model excludes:

- Loan identifiers and URLs
- Loan status as a predictor
- Issue date as a predictor
- Payments and recoveries
- Post-origination servicing fields
- Hardship and settlement information
- Timing-unconfirmed follow-up fields
- FICO engineered features pending lineage reconciliation
- Geographic state
- Data-quality flags and duplicate indicators

## 9. Saved model artifacts

- logistic_regression.joblib
- random_forest.joblib
- gradient_boosting.joblib
- champion_calibrated.joblib

## 10. Reports

The reports directory includes:

- Model comparison
- Hyperparameter tuning results
- Feature importance
- Feature eligibility
- Leakage audit
- Confusion matrix
- Classification report
- Calibration results
- ROC and precision-recall curves
- Model card
- Final evaluation report
- Verification report

## 11. Limitations

This is a historical loan-outcome classifier, not a fixed-horizon
regulatory probability-of-default model.

The dataset contains resolved and unresolved loans. Training only on
resolved records introduces potential maturity and selection bias,
particularly for recent vintages.

The model is an exploratory portfolio analytics artifact and should
not be used as an automated lending approval or rejection system.

Additional model stability, fairness, monitoring and point-in-time
validation would be needed before operational use.

---

**Phase 5 status: COMPLETED**
