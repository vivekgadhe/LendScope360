from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd


ROOT = Path.cwd()

summary_path = ROOT / "reports/phase5/phase5_summary.json"
summary = json.loads(summary_path.read_text(encoding="utf-8"))

checks = {}

checks["phase_status_completed"] = summary["status"] == "completed"
checks["dataset_rows_scanned"] = (
    summary["rows_scanned"] == 2_260_701
)
checks["feature_count_positive"] = summary["feature_count"] > 0
checks["all_three_model_families"] = len(summary["models_saved"]) == 4
checks["champion_exists"] = bool(summary["champion_family"])

metrics = summary["test_metrics"]

for metric in [
    "roc_auc",
    "pr_auc",
    "accuracy",
    "precision",
    "recall",
    "f1",
]:
    checks[f"metric_{metric}_valid"] = (
        0.0 <= float(metrics[metric]) <= 1.0
    )

checks["test_not_used_for_model_selection"] = (
    summary["test_was_used_for_model_selection"] is False
)

checks["source_dataset_unchanged"] = (
    summary["source_dataset_modified"] is False
)

# Strict leakage check.
audit = pd.read_csv(
    ROOT / "reports/phase5/leakage_audit.csv"
)

included = set(
    audit.loc[
        audit["decision"] == "INCLUDED",
        "field",
    ].astype(str)
)

for forbidden in [
    "loan_status",
    "issue_d",
    "id",
    "member_id",
    "url",
    "total_pymnt",
    "recoveries",
    "last_pymnt_amnt",
    "last_fico_range_low",
    "last_fico_range_high",
    "p2_fico_midpoint",
    "p2_fico_range_width",
    "addr_state",
]:
    checks[f"leakage_excluded_{forbidden}"] = forbidden not in included

# Verify model artifacts can be loaded.
model_files = [
    "logistic_regression.joblib",
    "random_forest.joblib",
    "gradient_boosting.joblib",
    "champion_calibrated.joblib",
]

for filename in model_files:
    path = ROOT / "models/phase5" / filename
    bundle = joblib.load(path)

    checks[f"load_{filename}"] = (
        "estimator" in bundle
        and "preprocessor" in bundle
        and len(bundle["feature_columns"]) > 0
    )

# Verify model comparison results.
comparison = pd.read_csv(
    ROOT / "reports/phase5/model_comparison.csv"
)

checks["comparison_has_four_rows"] = len(comparison) == 4

families = set(comparison["model_family"].astype(str))

checks["comparison_contains_logistic"] = (
    "Logistic Regression" in families
)

checks["comparison_contains_random_forest"] = (
    "Random Forest" in families
)

checks["comparison_contains_gradient_boosting"] = (
    "Gradient Boosting" in families
)

checks["comparison_contains_calibrated_champion"] = any(
    name.endswith("- Calibrated") for name in families
)

# Verify chronological order.
split = json.loads(
    (
        ROOT / "data/analytics/phase5/phase5_data_split_summary.json"
    ).read_text(encoding="utf-8")
)

boundaries = split["boundaries"]

checks["chronological_split_valid"] = (
    boundaries["first_month"]
    < boundaries["train_end"]
    < boundaries["validation_end"]
    < boundaries["last_month"]
)

failed = [
    name for name, passed in checks.items()
    if not passed
]

result = {
    "phase": 5,
    "status": "passed" if not failed else "failed",
    "checks_passed": len(checks) - len(failed),
    "checks_failed": len(failed),
    "failures": failed,
    "champion": summary["champion_family"],
    "test_metrics": metrics,
}

destination = ROOT / "reports/phase5/phase5_verification.json"

destination.write_text(
    json.dumps(result, indent=2),
    encoding="utf-8",
)

print(json.dumps(result, indent=2))

if failed:
    raise SystemExit("PHASE 5 VERIFICATION FAILED")

print("\nPHASE 5 VERIFICATION PASSED")

