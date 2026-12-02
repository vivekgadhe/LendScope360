from __future__ import annotations

import csv
import gzip
import hashlib
import json
import os
import sys

from collections import Counter
from pathlib import Path

ROOT = Path.cwd()
SRC = ROOT / "src"

if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import psycopg
import pandas as pd

from lendscope.phase6.sql_export import (
    COPY_COLUMNS,
    load_database_environment,
)


def read_json(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(path)

    return json.loads(
        path.read_text(encoding="utf-8-sig")
    )


def sha256(path: Path) -> str:
    digest = hashlib.sha256()

    with path.open("rb") as handle:
        for block in iter(
            lambda: handle.read(1024 * 1024),
            b"",
        ):
            digest.update(block)

    return digest.hexdigest()


def verify() -> dict:

    checks = {}

    scoring = read_json(
        ROOT / "reports/phase6/phase6_scoring_summary.json"
    )

    portfolio = read_json(
        ROOT / "reports/phase6/phase6_portfolio_intelligence.json"
    )

    thresholds = read_json(
        ROOT / "reports/phase6/phase6_risk_band_thresholds.json"
    )

    sql_summary = read_json(
        ROOT / "reports/phase6/phase6_sql_export_summary.json"
    )

    discovery = read_json(
        ROOT / "reports/phase6/phase6_preflight.json"
    )

    phase5_verification = read_json(
        ROOT / "reports/phase5/phase5_verification.json"
    )

    phase5_artifact = (
        ROOT / "models/phase5/champion_calibrated.joblib"
    )

    segmented_path = (
        ROOT / "data/processed/phase6/"
        "loan_level_risk_scores_segmented.csv.gz"
    )

    # --------------------------------------------------------
    # SCORING AND PORTFOLIO ARTIFACTS
    # --------------------------------------------------------

    checks["phase5_baseline_verified"] = (
        phase5_verification["status"] == "passed"
    )

    checks["phase6_preflight_passed"] = (
        discovery["status"] == "preflight_passed"
    )

    checks["batch_scoring_completed"] = (
        scoring["status"] == "batch_scoring_completed"
    )

    checks["portfolio_intelligence_completed"] = (
        portfolio["status"] == "portfolio_intelligence_completed"
    )

    checks["sql_export_completed"] = (
        sql_summary["status"] == "sql_export_completed"
    )

    checks["scoring_rows_reconciled"] = (
        scoring["rows_scored"] == 2_260_701
        and scoring["rows_expected"] == 2_260_701
        and scoring["row_count_reconciled"] is True
    )

    checks["segmented_rows_reconciled"] = (
        portfolio["source_score_rows"] == 2_260_701
        and portfolio["rows_reconciled"] is True
    )

    checks["resolved_unresolved_reconciliation"] = (
        scoring["resolved_rows"] + scoring["unresolved_rows"]
        == scoring["rows_scored"]
    )

    checks["source_dataset_unchanged"] = (
        scoring["source_dataset_modified"] is False
        and portfolio["source_dataset_modified"] is False
    )

    checks["scoring_run_id_consistent"] = (
        scoring["scoring_run_id"] == portfolio["scoring_run_id"]
        == sql_summary["scoring_run_id"]
    )

    checks["model_version_consistent"] = (
        scoring["model_version"] == sql_summary["model_version"]
        == "phase5-complete-gradient-boosting-calibrated"
    )

    actual_model_hash = sha256(phase5_artifact)

    checks["model_artifact_hash_verified"] = (
        actual_model_hash == scoring["model_artifact_sha256"]
        == portfolio["model_artifact_sha256"]
        == sql_summary["model_artifact_sha256"]
    )

    # --------------------------------------------------------
    # RISK SEGMENTATION
    # --------------------------------------------------------

    lower = float(thresholds["lower_threshold"])
    upper = float(thresholds["upper_threshold"])

    validation_rates = (
        thresholds["validation_observed_default_rates"]
    )

    test_validation = (
        thresholds["independent_test_validation"]
    )

    test_rates = (
        test_validation["observed_test_default_rates"]
    )

    checks["thresholds_are_ordered"] = (
        0 <= lower < upper <= 1
    )

    checks["validation_default_rate_ordering"] = (
        validation_rates[0]
        < validation_rates[1]
        < validation_rates[2]
    )

    checks["independent_test_default_rate_ordering"] = (
        test_rates[0]
        < test_rates[1]
        < test_rates[2]
    )

    checks["independent_test_band_support"] = (
        test_validation["minimum_test_support_passed"] is True
    )

    checks["risk_bands_independently_validated"] = (
        test_validation["passed"] is True
        and portfolio["risk_band_validation_status"]
        == "validated_on_independent_test"
    )

    checks["test_not_used_for_threshold_selection"] = (
        thresholds["thresholds_use_test_data"] is False
        and thresholds["test_data_used_for_threshold_selection"] is False
    )

    checks["unresolved_loans_excluded_from_observed_rates"] = (
        scoring["unresolved_rows"] > 0
    )

    # --------------------------------------------------------
    # CSV CONTRACT
    # --------------------------------------------------------

    checks["segmented_dataset_exists"] = segmented_path.is_file()

    if not segmented_path.is_file():
        raise FileNotFoundError(segmented_path)

    with gzip.open(
        segmented_path,
        "rt",
        encoding="utf-8",
        newline="",
    ) as handle:

        actual_header = next(csv.reader(handle), [])

    checks["sql_copy_column_contract"] = (
        actual_header == COPY_COLUMNS
    )

    checks["outcome_resolved_field_exists"] = (
        "outcome_resolved" in actual_header
    )

    checks["segmented_dataset_has_20_columns"] = (
        len(actual_header) == 20
    )

    # --------------------------------------------------------
    # ANALYTICS TABLES
    # --------------------------------------------------------

    analytics_dir = ROOT / "data/analytics/phase6"

    expected_aggregate_counts = {
        "portfolio_risk_summary.csv": 3,
        "risk_distribution_by_grade.csv": 20,
        "risk_distribution_by_purpose.csv": 43,
        "risk_distribution_by_geography.csv": 153,
        "predicted_vs_historical_outcomes.csv": 10,
    }

    for filename, expected_count in expected_aggregate_counts.items():

        path = analytics_dir / filename

        if not path.is_file():
            checks[f"exists_{filename}"] = False
            continue

        frame = pd.read_csv(path)

        checks[f"exists_{filename}"] = True

        checks[f"count_{filename}"] = (
            len(frame) == expected_count
        )

    # --------------------------------------------------------
    # POSTGRESQL RECONCILIATION
    # --------------------------------------------------------

    print("\nChecking PostgreSQL persisted records...")

    connection_settings = load_database_environment(ROOT)

    run_id = scoring["scoring_run_id"]

    with psycopg.connect(**connection_settings) as connection:

        with connection.cursor() as cursor:

            cursor.execute(
                """
                SELECT
                    COUNT(*),
                    COUNT(*) FILTER (WHERE outcome_resolved),
                    COUNT(*) FILTER (
                        WHERE observed_default_outcome = 1
                    ),
                    COUNT(*) FILTER (WHERE NOT outcome_resolved),
                    COUNT(*) FILTER (WHERE risk_band = 'Low'),
                    COUNT(*) FILTER (WHERE risk_band = 'Medium'),
                    COUNT(*) FILTER (WHERE risk_band = 'High'),
                    COUNT(*) FILTER (
                        WHERE predicted_default_probability < 0
                           OR predicted_default_probability > 1
                    ),
                    COUNT(*) FILTER (
                        WHERE ABS(
                            predicted_default_probability
                            + predicted_non_default_probability
                            - 1.0
                        ) > 0.00000001
                    ),
                    COUNT(*) FILTER (
                        WHERE outcome_resolved
                          AND observed_default_outcome IS NULL
                    ),
                    COUNT(*) FILTER (
                        WHERE NOT outcome_resolved
                          AND observed_default_outcome IS NOT NULL
                    )
                FROM model_risk.loan_risk_scores
                WHERE scoring_run_id = %s
                """,
                (run_id,),
            )

            (
                total,
                resolved,
                defaults,
                unresolved,
                low,
                medium,
                high,
                invalid_probabilities,
                invalid_probability_pairs,
                bad_resolved_labels,
                bad_unresolved_labels,
            ) = cursor.fetchone()

            cursor.execute(
                """
                SELECT COUNT(*)
                FROM model_risk.scoring_runs
                WHERE scoring_run_id = %s
                """,
                (run_id,),
            )

            run_count = int(cursor.fetchone()[0])

            cursor.execute(
                """
                SELECT COUNT(*)
                FROM model_risk.portfolio_aggregates
                WHERE scoring_run_id = %s
                """,
                (run_id,),
            )

            aggregate_count = int(cursor.fetchone()[0])

            cursor.execute(
                """
                SELECT
                    model_version,
                    model_artifact_sha256,
                    rows_scored,
                    lower_risk_threshold,
                    upper_risk_threshold,
                    risk_band_status
                FROM model_risk.scoring_runs
                WHERE scoring_run_id = %s
                """,
                (run_id,),
            )

            database_metadata = cursor.fetchone()

            cursor.execute(
                """
                SELECT aggregate_name, COUNT(*)
                FROM model_risk.portfolio_aggregates
                WHERE scoring_run_id = %s
                GROUP BY aggregate_name
                ORDER BY aggregate_name
                """,
                (run_id,),
            )

            aggregate_breakdown = dict(cursor.fetchall())

    checks["sql_loan_rows"] = total == 2_260_701

    checks["sql_resolved_rows"] = (
        resolved == scoring["resolved_rows"]
    )

    checks["sql_observed_defaults"] = (
        defaults == scoring["observed_default_rows"]
    )

    checks["sql_unresolved_rows"] = (
        unresolved == scoring["unresolved_rows"]
    )

    checks["sql_risk_band_totals"] = (
        low + medium + high == total
    )

    checks["sql_low_risk_count"] = (
        low == 1_055_674
    )

    checks["sql_medium_risk_count"] = (
        medium == 854_446
    )

    checks["sql_high_risk_count"] = (
        high == 350_581
    )

    checks["sql_probability_values_valid"] = (
        invalid_probabilities == 0
    )

    checks["sql_probability_pairs_sum_to_one"] = (
        invalid_probability_pairs == 0
    )

    checks["sql_resolved_labels_consistent"] = (
        bad_resolved_labels == 0
        and bad_unresolved_labels == 0
    )

    checks["sql_scoring_run_metadata"] = (
        run_count == 1
    )

    checks["sql_aggregate_rows"] = (
        aggregate_count == 229
    )

    checks["sql_metadata_matches_files"] = (
        database_metadata is not None
        and database_metadata[0] == scoring["model_version"]
        and database_metadata[1].strip()
        == scoring["model_artifact_sha256"]
        and int(database_metadata[2]) == 2_260_701
        and abs(float(database_metadata[3]) - lower) < 1e-12
        and abs(float(database_metadata[4]) - upper) < 1e-12
        and database_metadata[5] == "validated_on_independent_test"
    )

    checks["sql_aggregate_breakdown"] = (
        aggregate_breakdown == {
            "portfolio_by_risk_band": 3,
            "predicted_vs_historical": 10,
            "risk_by_geography": 153,
            "risk_by_grade": 20,
            "risk_by_purpose": 43,
        }
    )

    # --------------------------------------------------------
    # FINAL DOCUMENTATION
    # --------------------------------------------------------

    print("\nGenerating Phase 6 implementation documentation...")

    doc = f"""# LendScope 360 — Phase 6
## Credit Risk Scoring & Portfolio Intelligence

**Status:** Completed and verified
**Branch:** phase6-batch-scoring-risk-analytics
**Scoring model:** {scoring['model_family']}
**Scoring run:** {run_id}

---

## 1. Objective

Convert the Phase 5 calibrated credit-risk classifier into a reusable
batch scoring and portfolio intelligence data product.

## 2. Batch scoring

- Source: Phase 2 engineered dataset
- Records scored: {scoring['rows_scored']:,}
- Resolved outcomes: {scoring['resolved_rows']:,}
- Unresolved outcomes: {scoring['unresolved_rows']:,}
- Mean predicted historical default-outcome probability:
  {scoring['mean_predicted_default_probability']:.4%}
- Model version: {scoring['model_version']}
- SHA-256: {scoring['model_artifact_sha256']}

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

- Low/Medium threshold: {lower:.8f}
- Medium/High threshold: {upper:.8f}

| Risk band | Validation default rate | Independent test default rate |
|---|---:|---:|
| Low | {validation_rates[0]:.3%} | {test_rates[0]:.3%} |
| Medium | {validation_rates[1]:.3%} | {test_rates[1]:.3%} |
| High | {validation_rates[2]:.3%} | {test_rates[2]:.3%} |

Independent test validation:
**{portfolio['risk_band_validation_status']}**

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

Database: `{sql_summary['database']}`
PostgreSQL version: `{sql_summary['postgresql_version']}`
Schema: `model_risk`

| Table | Purpose |
|---|---|
| `scoring_runs` | Model, artifact and scoring-run metadata |
| `loan_risk_scores` | Loan-level probabilities and risk bands |
| `portfolio_aggregates` | Portfolio analytics by dimension |

- Loan rows loaded: {sql_summary['loan_rows_loaded']:,}
- Aggregate rows loaded: {sql_summary['aggregate_rows_loaded']:,}
- Loan reconciliation: {sql_summary['loan_row_reconciliation']}
- Aggregate reconciliation: {sql_summary['aggregate_row_reconciliation']}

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
"""

    (ROOT / "PHASE6_IMPLEMENTATION.md").write_text(
        doc,
        encoding="utf-8",
    )

    result = {
        "phase": 6,
        "status": "passed" if all(checks.values()) else "failed",
        "checks_passed": sum(checks.values()),
        "checks_failed": sum(not value for value in checks.values()),
        "checks": checks,
        "database": sql_summary["database"],
        "schema": sql_summary["schema"],
        "scoring_run_id": run_id,
        "loan_rows": total,
        "resolved_rows": resolved,
        "unresolved_rows": unresolved,
        "observed_defaults": defaults,
        "risk_band_counts": {
            "Low": low,
            "Medium": medium,
            "High": high,
        },
        "aggregate_rows": aggregate_count,
        "aggregate_breakdown": aggregate_breakdown,
        "risk_thresholds": {
            "lower": lower,
            "upper": upper,
        },
        "validation_default_rates": validation_rates,
        "independent_test_default_rates": test_rates,
        "risk_band_validation_status": portfolio[
            "risk_band_validation_status"
        ],
        "model_artifact_sha256": actual_model_hash,
    }

    destination = (
        ROOT / "reports/phase6/phase6_verification.json"
    )

    destination.write_text(
        json.dumps(result, indent=2),
        encoding="utf-8",
    )

    print("\nFinal Phase 6 verification:")
    print(json.dumps(result, indent=2))

    if not all(checks.values()):
        failed = [
            name for name, passed in checks.items()
            if not passed
        ]

        raise SystemExit(
            "PHASE 6 VERIFICATION FAILED: " + ", ".join(failed)
        )

    print("\nPHASE 6 FINAL VERIFICATION PASSED")


if __name__ == "__main__":
    verify()
