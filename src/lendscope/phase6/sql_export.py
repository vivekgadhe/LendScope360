from __future__ import annotations

import argparse
import csv
import gzip
import json
import os
import time

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import psycopg


AGGREGATE_SPECS = {
    "portfolio_risk_summary.csv": (
        "portfolio_by_risk_band",
        "risk_band",
        None,
    ),
    "risk_distribution_by_grade.csv": (
        "risk_by_grade",
        "grade",
        "risk_band",
    ),
    "risk_distribution_by_purpose.csv": (
        "risk_by_purpose",
        "purpose",
        "risk_band",
    ),
    "risk_distribution_by_geography.csv": (
        "risk_by_geography",
        "addr_state",
        "risk_band",
    ),
    "predicted_vs_historical_outcomes.csv": (
        "predicted_vs_historical",
        "cohort_split",
        "risk_band",
    ),
}

COPY_COLUMNS = [
    "loan_id",
    "issue_d",
    "grade",
    "purpose",
    "addr_state",
    "funded_amnt",
    "actual_loan_status",
    "observed_default_outcome",
    "outcome_resolved",
    "predicted_default_probability",
    "predicted_non_default_probability",
    "predicted_default_at_model_threshold",
    "model_decision_threshold",
    "scoring_run_id",
    "scored_at_utc",
    "model_version",
    "model_family",
    "model_artifact_sha256",
    "risk_band",
    "cohort_split",
]


def parse_env_file(path: Path) -> dict[str, str]:
    """Read KEY=VALUE entries without printing secret values."""

    result = {}

    for line in path.read_text(
        encoding="utf-8-sig"
    ).splitlines():

        text = line.strip()

        if not text or text.startswith("#") or "=" not in text:
            continue

        key, value = text.split("=", 1)

        key = key.strip()
        value = value.strip()

        if (
            len(value) >= 2
            and value[0] == value[-1]
            and value[0] in {"'", '"'}
        ):
            value = value[1:-1]

        result[key] = value

    return result


def load_database_environment(root: Path) -> dict[str, Any]:

    env_path = root / ".env.phase4"

    if not env_path.is_file():
        raise FileNotFoundError(env_path)

    values = parse_env_file(env_path)

    for key, value in values.items():
        os.environ.setdefault(key, value)

    password = os.environ.get("LENDSCOPE_DB_PASSWORD")

    if not password:
        raise RuntimeError(
            "LENDSCOPE_DB_PASSWORD is missing from the SQL environment."
        )

    return {
        "host": os.getenv("LENDSCOPE_DB_HOST", "127.0.0.1"),
        "port": int(os.getenv("LENDSCOPE_DB_PORT", "5434")),
        "dbname": os.getenv("LENDSCOPE_DB_NAME", "lendscope_warehouse"),
        "user": os.getenv("LENDSCOPE_DB_USER", "lendscope_user"),
        "password": password,
        "connect_timeout": 20,
        "application_name": "LendScope360_Phase6",
    }


def aggregate_dimensions(
    aggregate_name: str,
    row: dict[str, Any],
) -> tuple[str, str]:

    specs = {
        "portfolio_by_risk_band": ("risk_band", None),
        "risk_by_grade": ("grade", "risk_band"),
        "risk_by_purpose": ("purpose", "risk_band"),
        "risk_by_geography": ("addr_state", "risk_band"),
        "predicted_vs_historical": ("cohort_split", "risk_band"),
    }

    if aggregate_name not in specs:
        raise ValueError(
            f"Unknown aggregate name: {aggregate_name}"
        )

    first, second = specs[aggregate_name]

    dimension_1 = row.get(first)
    dimension_2 = row.get(second) if second else "(All)"

    return (
        str(dimension_1) if pd.notna(dimension_1) else "(Missing)",
        str(dimension_2) if pd.notna(dimension_2) else "(All)",
    )


def safe_json_value(value: Any) -> Any:

    if value is None:
        return None

    if pd.isna(value):
        return None

    if isinstance(value, np.generic):
        return value.item()

    return value


def clean_json_record(
    record: dict[str, Any],
) -> dict[str, Any]:

    return {
        str(key): safe_json_value(value)
        for key, value in record.items()
    }


def load_ddl(root: Path, connection) -> None:

    ddl_path = root / "sql" / "phase6" / "001_create_model_risk_schema.sql"

    if not ddl_path.is_file():
        raise FileNotFoundError(ddl_path)

    connection.execute(
        ddl_path.read_text(encoding="utf-8-sig"),
        prepare=False,
    )


def insert_scoring_run(
    cursor,
    scoring: dict[str, Any],
    portfolio: dict[str, Any],
    thresholds: dict[str, Any],
) -> None:

    risk_thresholds = portfolio["risk_band_thresholds"]

    cursor.execute(
        """
        INSERT INTO model_risk.scoring_runs (
            scoring_run_id,
            scored_at_utc,
            model_version,
            model_family,
            model_artifact,
            model_artifact_sha256,
            model_decision_threshold,
            target_definition,
            probability_interpretation,
            source_dataset,
            rows_scored,
            resolved_rows,
            unresolved_rows,
            risk_band_status,
            lower_risk_threshold,
            upper_risk_threshold
        )
        VALUES (
            %s, %s, %s, %s, %s, %s, %s, %s,
            %s, %s, %s, %s, %s, %s, %s, %s
        )
        ON CONFLICT (scoring_run_id)
        DO UPDATE SET
            scored_at_utc = EXCLUDED.scored_at_utc,
            model_version = EXCLUDED.model_version,
            model_family = EXCLUDED.model_family,
            model_artifact = EXCLUDED.model_artifact,
            model_artifact_sha256 = EXCLUDED.model_artifact_sha256,
            model_decision_threshold = EXCLUDED.model_decision_threshold,
            rows_scored = EXCLUDED.rows_scored,
            resolved_rows = EXCLUDED.resolved_rows,
            unresolved_rows = EXCLUDED.unresolved_rows,
            risk_band_status = EXCLUDED.risk_band_status,
            lower_risk_threshold = EXCLUDED.lower_risk_threshold,
            upper_risk_threshold = EXCLUDED.upper_risk_threshold
        """,
        (
            scoring["scoring_run_id"],
            scoring["scored_at_utc"],
            scoring["model_version"],
            scoring["model_family"],
            scoring["model_artifact"],
            scoring["model_artifact_sha256"],
            scoring["model_decision_threshold"],
            scoring["target_definition"],
            scoring["probability_interpretation"],
            scoring["dataset"],
            scoring["rows_scored"],
            scoring["resolved_rows"],
            scoring["unresolved_rows"],
            portfolio["risk_band_validation_status"],
            risk_thresholds["lower"],
            risk_thresholds["upper"],
        ),
    )


def replace_loan_scores(
    cursor,
    score_path: Path,
    run_id: str,
) -> int:

    cursor.execute(
        """
        DELETE FROM model_risk.loan_risk_scores
        WHERE scoring_run_id = %s
        """,
        (run_id,),
    )

    # Reject positional schema mismatches before PostgreSQL COPY.
    with gzip.open(
        score_path,
        "rt",
        encoding="utf-8",
        newline="",
    ) as source:
        source_header = next(csv.reader(source), [])

    if source_header != COPY_COLUMNS:
        raise RuntimeError(
            "Segmented score CSV header does not match PostgreSQL COPY contract. "
            f"Expected {COPY_COLUMNS}; received {source_header}"
        )

    columns_sql = ", ".join(COPY_COLUMNS)

    copy_sql = f"""
        COPY model_risk.loan_risk_scores ({columns_sql})
        FROM STDIN
        WITH (FORMAT CSV, HEADER TRUE, NULL '')
    """

    rows_streamed = 0

    with gzip.open(
        score_path,
        "rt",
        encoding="utf-8",
        newline="",
    ) as source:

        with cursor.copy(copy_sql) as copy:

            while True:

                content = source.read(1024 * 1024)

                if not content:
                    break

                copy.write(content)

    cursor.execute(
        """
        SELECT COUNT(*)
        FROM model_risk.loan_risk_scores
        WHERE scoring_run_id = %s
        """,
        (run_id,),
    )

    rows_streamed = int(cursor.fetchone()[0])

    return rows_streamed


def replace_portfolio_aggregates(
    cursor,
    root: Path,
    run_id: str,
) -> int:

    analytics_dir = (
        root / "data" / "analytics" / "phase6"
    )

    cursor.execute(
        """
        DELETE FROM model_risk.portfolio_aggregates
        WHERE scoring_run_id = %s
        """,
        (run_id,),
    )

    inserted = 0

    insert_sql = """
        INSERT INTO model_risk.portfolio_aggregates (
            scoring_run_id,
            aggregate_name,
            dimension_1,
            dimension_2,
            metrics
        )
        VALUES (%s, %s, %s, %s, %s::jsonb)
        ON CONFLICT (
            scoring_run_id,
            aggregate_name,
            dimension_1,
            dimension_2
        )
        DO UPDATE SET metrics = EXCLUDED.metrics
    """

    for filename, (
        aggregate_name,
        _dimension_1,
        _dimension_2,
    ) in AGGREGATE_SPECS.items():

        path = analytics_dir / filename

        if not path.is_file():
            raise FileNotFoundError(path)

        frame = pd.read_csv(path)

        rows = []

        for raw_record in frame.to_dict(orient="records"):

            record = clean_json_record(raw_record)

            dimension_1, dimension_2 = aggregate_dimensions(
                aggregate_name,
                record,
            )

            rows.append((
                run_id,
                aggregate_name,
                dimension_1,
                dimension_2,
                json.dumps(
                    record,
                    allow_nan=False,
                    default=str,
                ),
            ))

        if rows:
            cursor.executemany(
                insert_sql,
                rows,
            )

        inserted += len(rows)

    return inserted


def run_sql_export(root: Path) -> dict[str, Any]:

    root = Path(root).resolve()

    print("\n[1/5] Reading Phase 6 scoring metadata...")

    scoring_path = (
        root / "reports" / "phase6"
        / "phase6_scoring_summary.json"
    )

    portfolio_path = (
        root / "reports" / "phase6"
        / "phase6_portfolio_intelligence.json"
    )

    threshold_path = (
        root / "reports" / "phase6"
        / "phase6_risk_band_thresholds.json"
    )

    score_path = (
        root / "data" / "processed" / "phase6"
        / "loan_level_risk_scores_segmented.csv.gz"
    )

    for path in (
        scoring_path,
        portfolio_path,
        threshold_path,
        score_path,
    ):
        if not path.is_file():
            raise FileNotFoundError(path)

    scoring = json.loads(
        scoring_path.read_text(encoding="utf-8")
    )

    portfolio = json.loads(
        portfolio_path.read_text(encoding="utf-8")
    )

    thresholds = json.loads(
        threshold_path.read_text(encoding="utf-8")
    )

    if scoring["status"] != "batch_scoring_completed":
        raise RuntimeError("Batch scoring status is invalid.")

    if portfolio["status"] != "portfolio_intelligence_completed":
        raise RuntimeError("Portfolio intelligence status is invalid.")

    if portfolio["risk_band_validation_status"] != "validated_on_independent_test":
        raise RuntimeError("Risk bands are not independently validated.")

    run_id = scoring["scoring_run_id"]

    print("Scoring run:", run_id)
    print("Model:", scoring["model_version"])
    print("Rows:", f"{scoring['rows_scored']:,}")

    print("\n[2/5] Loading PostgreSQL connection settings...")

    connection_settings = load_database_environment(root)

    print(
        "Database:",
        connection_settings["dbname"],
        "@",
        connection_settings["host"],
        f":{connection_settings['port']}",
    )

    print("\n[3/5] Connecting and creating isolated model_risk schema...")

    aggregate_count_expected = 0

    for filename in AGGREGATE_SPECS:
        aggregate_count_expected += len(
            pd.read_csv(
                root / "data" / "analytics" / "phase6" / filename
            )
        )

    started = time.perf_counter()

    with psycopg.connect(**connection_settings) as connection:

        load_ddl(root, connection)

        with connection.cursor() as cursor:

            print("\n[4/5] Registering scoring run metadata...")

            insert_scoring_run(
                cursor,
                scoring,
                portfolio,
                thresholds,
            )

            print("Scoring run metadata registered.")

            print("\nLoading 2.26 million loan-level records using PostgreSQL COPY...")

            loan_rows = replace_loan_scores(
                cursor,
                score_path,
                run_id,
            )

            print(
                "Loan rows loaded:",
                f"{loan_rows:,}",
            )

            if loan_rows != int(scoring["rows_scored"]):
                raise RuntimeError(
                    f"SQL row count mismatch: {loan_rows:,} "
                    f"!= {scoring['rows_scored']:,}"
                )

            print("\nLoading portfolio aggregate records...")

            aggregate_rows = replace_portfolio_aggregates(
                cursor,
                root,
                run_id,
            )

            print(
                "Aggregate rows loaded:",
                aggregate_rows,
            )

            if aggregate_rows != aggregate_count_expected:
                raise RuntimeError(
                    "Portfolio aggregate row count mismatch."
                )

            cursor.execute(
                """
                SELECT
                    COUNT(*) AS total_rows,
                    COUNT(*) FILTER (
                        WHERE observed_default_outcome IS NOT NULL
                    ) AS resolved_rows,
                    COUNT(*) FILTER (
                        WHERE observed_default_outcome = 1
                    ) AS observed_defaults,
                    COUNT(*) FILTER (
                        WHERE risk_band = 'Low'
                    ) AS low_rows,
                    COUNT(*) FILTER (
                        WHERE risk_band = 'Medium'
                    ) AS medium_rows,
                    COUNT(*) FILTER (
                        WHERE risk_band = 'High'
                    ) AS high_rows
                FROM model_risk.loan_risk_scores
                WHERE scoring_run_id = %s
                """,
                (run_id,),
            )

            database_counts = cursor.fetchone()

            cursor.execute(
                """
                SELECT COUNT(*)
                FROM model_risk.portfolio_aggregates
                WHERE scoring_run_id = %s
                """,
                (run_id,),
            )

            database_aggregate_count = int(
                cursor.fetchone()[0]
            )

            cursor.execute(
                "SELECT current_database(), current_setting('server_version')"
            )

            database_name, server_version = cursor.fetchone()

        # Connection context commits only after all checks succeed.

    elapsed = time.perf_counter() - started

    result = {
        "phase": 6,
        "status": "sql_export_completed",
        "database": database_name,
        "postgresql_version": server_version,
        "schema": "model_risk",
        "scoring_run_id": run_id,
        "model_version": scoring["model_version"],
        "model_artifact_sha256": scoring["model_artifact_sha256"],
        "loan_rows_expected": int(scoring["rows_scored"]),
        "loan_rows_loaded": int(database_counts[0]),
        "resolved_rows_loaded": int(database_counts[1]),
        "observed_defaults_loaded": int(database_counts[2]),
        "low_risk_rows": int(database_counts[3]),
        "medium_risk_rows": int(database_counts[4]),
        "high_risk_rows": int(database_counts[5]),
        "aggregate_rows_expected": aggregate_count_expected,
        "aggregate_rows_loaded": database_aggregate_count,
        "loan_row_reconciliation": (
            int(database_counts[0]) == int(scoring["rows_scored"])
        ),
        "aggregate_row_reconciliation": (
            database_aggregate_count == aggregate_count_expected
        ),
        "risk_band_thresholds": portfolio["risk_band_thresholds"],
        "risk_band_validation_status": portfolio[
            "risk_band_validation_status"
        ],
        "copy_elapsed_seconds": round(elapsed, 2),
        "tables": [
            "model_risk.scoring_runs",
            "model_risk.loan_risk_scores",
            "model_risk.portfolio_aggregates",
        ],
        "password_logged": False,
    }

    if not result["loan_row_reconciliation"]:
        raise RuntimeError("SQL loan row reconciliation failed.")

    if not result["aggregate_row_reconciliation"]:
        raise RuntimeError("SQL aggregate reconciliation failed.")

    if sum(database_counts[3:6]) != int(database_counts[0]):
        raise RuntimeError("Risk band SQL counts do not reconcile.")

    destination = (
        root / "reports" / "phase6"
        / "phase6_sql_export_summary.json"
    )

    destination.write_text(
        json.dumps(result, indent=2),
        encoding="utf-8",
    )

    print("\n[5/5] SQL export completed and reconciled.")
    print(json.dumps(result, indent=2))

    return result


def main() -> None:

    parser = argparse.ArgumentParser(
        description="LendScope 360 Phase 6 PostgreSQL export."
    )

    parser.add_argument(
        "--root",
        type=Path,
        default=Path.cwd(),
    )

    args = parser.parse_args()

    run_sql_export(args.root)


if __name__ == "__main__":
    main()
