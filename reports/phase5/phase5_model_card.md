
# LendScope 360 - Phase 5 Model Card

## Model identity

- Champion: Gradient Boosting
- Type: Binary supervised classification
- Framework: Scikit-learn
- Calibration: Platt scaling
- Target: Historical resolved loan outcome

## Intended use

Exploratory portfolio risk ranking and historical outcome analysis for
loans with application/origination attributes available.

## Out-of-scope uses

- Fixed-horizon regulatory PD
- Expected credit loss calculations
- Automated loan approval or rejection
- Claims of regulatory compliance
- Claims of fairness without separate fairness testing

## Prediction target

Default = Charged Off or Default.
Non-default = Fully Paid.
Unresolved outcomes are excluded.

The two "Does not meet the credit policy" terminal variants are mapped
according to their explicit Fully Paid or Charged Off suffix.

## Feature availability

The baseline uses approved application-time and origination-time features.
It is not a pre-approval model because grade, subgrade, interest rate and
funded-loan attributes may only be available after terms are established.

## Validation

Chronological 70/15/15 issue-month split.
Hyperparameters selected with validation PR-AUC.
Calibration fitted on an independent training-period holdout.
Decision threshold selected on validation F1.
Test used only for final evaluation.

## Fairness and governance

Geographic state is excluded from the baseline feature set.
This does not establish that the remaining variables are free of proxy
effects. Further fairness, stability, monitoring and legal reviews are
required before any real-world lending use.

## Known limitations

- Resolved-loan selection bias
- Vintage maturity differences
- Historical snapshot outcome definitions
- Local execution sample caps
- FICO engineered feature lineage remains unresolved

## Champion test metrics

{
  "roc_auc": 0.6996307315348854,
  "pr_auc": 0.363379182836827,
  "accuracy": 0.6648,
  "precision": 0.33555555555555555,
  "recall": 0.6129417382999045,
  "f1": 0.4336881229937489,
  "brier_score": 0.15371008162880556,
  "log_loss": 0.4764819874623585
}
