from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import pandas as pd


APPLICATION_FEATURES = [
    "p2_term_months",
    "p2_emp_length_years_est",
    "p2_loan_amnt_validated",
    "p2_annual_inc_validated",
    "p2_dti_validated_pct",
    "p2_revol_util_validated_pct",
    "p2_is_joint_application",
    "p2_household_annual_income_validated",
    "p2_household_dti_validated_pct",
    "p2_loan_to_household_income_ratio",
    "p2_log_loan_amnt",
    "p2_log_annual_inc",
    "p2_revolving_balance_to_income_ratio",
    "p2_open_to_total_account_ratio",
    "p2_has_recent_2yr_delinquency",
    "p2_has_public_record",
    "delinq_2yrs",
    "inq_last_6mths",
    "mths_since_last_delinq",
    "mths_since_last_record",
    "open_acc",
    "pub_rec",
    "revol_bal",
    "total_acc",
    "home_ownership",
    "verification_status",
    "purpose",
    "addr_state",
]

ISSUANCE_FEATURES = [
    "p2_grade_risk_ordinal",
    "p2_subgrade_risk_ordinal",
    "p2_credit_history_months_at_issue",
    "p2_funded_amnt_validated",
    "p2_int_rate_validated_pct",
    "p2_installment_to_household_monthly_income_ratio",
    "p2_funded_to_requested_ratio",
    "initial_list_status",
    "disbursement_method",
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--summary", required=True)
    parser.add_argument("--root", required=True)
    args = parser.parse_args()

    dataset = Path(args.dataset).resolve()
    summary_path = Path(args.summary).resolve()
    root = Path(args.root).resolve()

    summary = json.loads(summary_path.read_text(encoding="utf-8"))

    print("\n[1/5] Reading dataset schema...")
    header = pd.read_csv(dataset, compression="infer", nrows=0)
    columns = list(header.columns)
    column_set = set(columns)

    required = {"loan_status", "issue_d"}
    missing_required = sorted(required - column_set)

    if missing_required:
        raise RuntimeError(
            f"Required fields missing from Phase 2 output: {missing_required}"
        )

    print(f"Dataset columns: {len(columns)}")
    print("Required fields: loan_status, issue_d")

    print("\n[2/5] Scanning loan-status distribution...")
    counts: Counter[str] = Counter()
    minimum_date = None
    maximum_date = None
    scanned_rows = 0

    for chunk in pd.read_csv(
        dataset,
        compression="infer",
        usecols=["loan_status", "issue_d"],
        dtype={"loan_status": "string", "issue_d": "string"},
        chunksize=150_000,
        low_memory=False,
    ):
        statuses = chunk["loan_status"].str.strip()
        counts.update(
            statuses.fillna("(Missing)").value_counts().to_dict()
        )

        dates = pd.to_datetime(
            chunk["issue_d"].str.strip(),
            format="mixed",
            errors="coerce",
        )

        chunk_min = dates.min()
        chunk_max = dates.max()

        if pd.notna(chunk_min):
            minimum_date = (
                chunk_min if minimum_date is None
                else min(minimum_date, chunk_min)
            )

        if pd.notna(chunk_max):
            maximum_date = (
                chunk_max if maximum_date is None
                else max(maximum_date, chunk_max)
            )

        scanned_rows += len(chunk)
        print(f"Scanned {scanned_rows:,} records...", flush=True)

    print("\nLoan status counts:")
    for status, count in counts.most_common():
        print(f"  {status:<35} {count:>12,}")

    print("\n[3/5] Checking chronological coverage...")
    print(f"Earliest issue date: {minimum_date}")
    print(f"Latest issue date:   {maximum_date}")

    print("\n[4/5] Auditing predictor availability...")
    application = [
        field for field in APPLICATION_FEATURES if field in column_set
    ]
    issuance = [
        field for field in ISSUANCE_FEATURES if field in column_set
    ]

    print(f"\nApplication-time candidates ({len(application)}):")
    for field in application:
        print(f"  + {field}")

    print(f"\nOrigination-time candidates ({len(issuance)}):")
    for field in issuance:
        print(f"  + {field}")

    # Explicitly excluded because of the Phase 2 lineage inconsistency.
    excluded_fico = [
        field for field in ("p2_fico_midpoint", "p2_fico_range_width")
        if field in column_set
    ]

    excluded_quality = [
        field for field in columns
        if field.startswith("p2_flag_")
        or field == "p2_duplicate_loan_id_flag"
    ]

    print("\nExplicitly excluded:")
    print("  FICO engineered fields pending lineage reconciliation:",
          excluded_fico)
    print("  Quality flags / duplicate indicator:",
          excluded_quality)

    print("\n[5/5] Saving Phase 5 discovery results...")

    output_dir = root / "data" / "analytics" / "phase5"
    output_dir.mkdir(parents=True, exist_ok=True)

    try:
        relative_dataset = str(dataset.relative_to(root))
    except ValueError:
        relative_dataset = str(dataset)

    result = {
        "phase": 5,
        "status": "discovery_completed",
        "dataset_path": relative_dataset,
        "phase2_summary_path": str(summary_path.relative_to(root)),
        "dataset_rows_scanned": scanned_rows,
        "dataset_columns": len(columns),
        "columns": columns,
        "target_field": "loan_status",
        "date_field": "issue_d",
        "status_counts": dict(counts),
        "earliest_issue_date": (
            str(minimum_date.date()) if minimum_date is not None else None
        ),
        "latest_issue_date": (
            str(maximum_date.date()) if maximum_date is not None else None
        ),
        "application_feature_candidates": application,
        "issuance_feature_candidates": issuance,
        "excluded_fico_lineage_pending": excluded_fico,
        "excluded_quality_features": excluded_quality,
        "phase2_row_reconciliation": summary["row_count_reconciled"],
    }

    destination = output_dir / "phase5_data_discovery.json"
    destination.write_text(
        json.dumps(result, indent=2),
        encoding="utf-8",
    )

    print(f"\nDiscovery report: {destination}")
    print("\nPHASE 5 DATA DISCOVERY COMPLETED")


if __name__ == "__main__":
    main()
