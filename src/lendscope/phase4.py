from __future__ import annotations

import argparse
import csv
import gzip
import json
import os
import re
from datetime import date, datetime
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

EXPECTED_SOURCE_COLUMNS = [
    "id", "issue_d", "term", "grade", "sub_grade", "purpose",
    "addr_state", "loan_amnt", "funded_amnt", "funded_amnt_inv",
    "int_rate", "installment", "annual_inc", "dti",
    "fico_range_low", "fico_range_high", "loan_status",
    "total_pymnt", "total_pymnt_inv", "total_rec_prncp",
    "total_rec_int", "total_rec_late_fee", "recoveries",
    "collection_recovery_fee", "out_prncp", "out_prncp_inv",
    "last_pymnt_d", "last_pymnt_amnt", "next_pymnt_d",
    "last_credit_pull_d", "p2_fico_midpoint",
    "p2_credit_history_months_at_issue",
    "p2_loan_to_household_income_ratio",
    "p2_household_annual_income_validated",
    "p2_household_dti_validated_pct", "issue_year", "issue_month",
]

ROOT = Path(__file__).resolve().parents[2]
SQL_DIR = ROOT / "sql" / "phase4"

AGGREGATE_SQL = {
    "grade": (
        "JOIN warehouse.dim_loan_grade d USING (loan_grade_key)",
        "d.grade_code",
    ),
    "subgrade": (
        "JOIN warehouse.dim_loan_grade d USING (loan_grade_key)",
        "d.subgrade_code",
    ),
    "purpose": (
        "JOIN warehouse.dim_loan_purpose d USING (purpose_key)",
        "d.purpose_name",
    ),
    "state": (
        "JOIN warehouse.dim_state d USING (state_key)",
        "d.state_code",
    ),
    "term": (
        "JOIN warehouse.dim_loan_term d USING (term_key)",
        "d.term_label",
    ),
    "loan_status": (
        "JOIN warehouse.dim_loan_status d USING (loan_status_key)",
        "d.status_name",
    ),
    "issue_year": ("", "COALESCE(f.issue_year::TEXT, '(Missing)')"),
    "issue_month": (
        "",
        "COALESCE(TO_CHAR(f.issue_month, 'YYYY-MM'), '(Missing)')",
    ),
    "vintage": ("", "COALESCE(f.issue_year::TEXT, '(Missing)')"),
    "income_band": (
        "JOIN warehouse.dim_income_band d USING (income_band_key)",
        "d.band_code",
    ),
    "dti_band": (
        "JOIN warehouse.dim_dti_band d USING (dti_band_key)",
        "d.band_code",
    ),
}


def parse_source_date(value: str | None) -> date | None:
    if value is None or not str(value).strip():
        return None

    text = str(value).strip()

    for fmt in ("%b-%Y", "%Y-%m-%d", "%Y-%m", "%m/%Y", "%m-%Y"):
        try:
            result = datetime.strptime(text, fmt).date()
            if fmt != "%Y-%m-%d":
                result = result.replace(day=1)
            return result
        except ValueError:
            continue

    try:
        return datetime.fromisoformat(text.replace("Z", "+00:00")).date()
    except ValueError:
        return None


def _decimal(value: Any) -> Decimal | None:
    if value is None:
        return None

    text = str(value).strip()

    if not text or text.casefold() in {"nan", "none", "null"}:
        return None

    try:
        return Decimal(
            text.replace(",", "").replace("$", "").replace("%", "")
        )
    except (InvalidOperation, ValueError):
        return None


def income_band_for_value(value: Any) -> str:
    amount = _decimal(value)

    if amount is None:
        return "(Missing/invalid)"
    if amount < 25000:
        return "<25k"
    if amount < 50000:
        return "25k-50k"
    if amount < 75000:
        return "50k-75k"
    if amount < 100000:
        return "75k-100k"
    if amount < 150000:
        return "100k-150k"

    return "150k+"


def dti_band_for_value(value: Any) -> str:
    amount = _decimal(value)

    if amount is None or amount < 0 or amount > Decimal("100.000001"):
        return "(Missing/invalid)"
    if amount < 10:
        return "0-10%"
    if amount < 20:
        return "10-20%"
    if amount < 30:
        return "20-30%"
    if amount < 40:
        return "30-40%"

    return "40-100%"


def fico_band_for_value(value: Any) -> str:
    amount = _decimal(value)

    if amount is None or amount < 300 or amount > 850:
        return "(Missing/invalid)"
    if amount < 580:
        return "<580"
    if amount < 620:
        return "580-619"
    if amount < 660:
        return "620-659"
    if amount < 700:
        return "660-699"
    if amount < 740:
        return "700-739"
    if amount < 780:
        return "740-779"

    return "780+"


def term_months_for_value(value: str | None) -> int | None:
    if value is None:
        return None

    match = re.search(r"([0-9]{1,3})", str(value))
    return int(match.group(1)) if match else None


def _settings() -> dict[str, Any]:
    password = os.environ.get("LENDSCOPE_DB_PASSWORD")

    if not password:
        raise RuntimeError(
            "LENDSCOPE_DB_PASSWORD is missing. "
            "Run scripts/phase4/complete_phase4.ps1."
        )

    return {
        "host": os.getenv("LENDSCOPE_DB_HOST", "127.0.0.1"),
        "port": int(os.getenv("LENDSCOPE_DB_PORT", "5434")),
        "dbname": os.getenv("LENDSCOPE_DB_NAME", "lendscope_warehouse"),
        "user": os.getenv("LENDSCOPE_DB_USER", "lendscope_user"),
        "password": password,
        "connect_timeout": 20,
        "application_name": "LendScope360_Phase4",
    }


def _connect():
    import psycopg
    return psycopg.connect(**_settings())


def _execute_sql(conn, filename: str) -> None:
    path = SQL_DIR / filename

    if not path.is_file():
        raise FileNotFoundError(path)

    conn.execute(path.read_text(encoding="utf-8"), prepare=False)


def check_source(input_path: Path) -> None:
    if not input_path.is_file():
        raise FileNotFoundError(input_path)

    with gzip.open(
        input_path,
        "rt",
        encoding="utf-8-sig",
        newline="",
    ) as handle:
        header = next(csv.reader(handle), None)

    if header != EXPECTED_SOURCE_COLUMNS:
        raise ValueError(
            "The Phase 3 fact CSV does not match the verified 37-column contract."
        )


def copy_source(conn, input_path: Path) -> int:
    check_source(input_path)

    columns = ", ".join(f'"{column}"' for column in EXPECTED_SOURCE_COLUMNS)

    copy_sql = (
        f"COPY staging.loan_source ({columns}) "
        "FROM STDIN WITH (FORMAT CSV, HEADER TRUE, NULL '')"
    )

    chars = 0

    with gzip.open(
        input_path,
        "rt",
        encoding="utf-8-sig",
        newline="",
    ) as handle:
        with conn.cursor().copy(copy_sql) as copy:
            while True:
                block = handle.read(1024 * 1024)

                if not block:
                    break

                copy.write(block)
                chars += len(block)

    return chars


def load_phase3_snapshots(conn, phase3_dir: Path) -> tuple[int, int]:
    aggregate_dir = phase3_dir / "aggregates"
    kpi_path = phase3_dir / "reports" / "portfolio_kpis.csv"

    if not aggregate_dir.is_dir():
        raise FileNotFoundError(aggregate_dir)

    if not kpi_path.is_file():
        raise FileNotFoundError(kpi_path)

    aggregate_count = 0

    with conn.cursor() as cur:

        for path in sorted(aggregate_dir.glob("agg_*.csv")):

            dimension = path.stem.removeprefix("agg_")

            if dimension not in AGGREGATE_SQL:
                raise ValueError(
                    f"Unexpected Phase 3 aggregate: {path.name}"
                )

            rows = []

            with path.open(
                "r",
                encoding="utf-8-sig",
                newline="",
            ) as handle:

                reader = csv.DictReader(handle)

                if dimension not in (reader.fieldnames or []):
                    raise ValueError(
                        f"{path.name} is missing dimension column '{dimension}'."
                    )

                for row in reader:

                    value = row.get(dimension) or "(Missing)"

                    clean_row = {
                        key: (
                            None
                            if val is None
                            or str(val).strip().casefold()
                            in {"", "nan", "none", "null"}
                            else str(val)
                        )
                        for key, val in row.items()
                    }

                    rows.append(
                        (
                            dimension,
                            str(value),
                            json.dumps(clean_row),
                        )
                    )

            if rows:
                cur.executemany(
                    """
                    INSERT INTO staging.phase3_aggregate_snapshot
                    (dimension_name, dimension_value, payload)
                    VALUES (%s, %s, %s::jsonb)
                    """,
                    rows,
                )

                aggregate_count += len(rows)

        kpis = []

        with kpi_path.open(
            "r",
            encoding="utf-8-sig",
            newline="",
        ) as handle:

            reader = csv.DictReader(handle)

            for row in reader:
                value = _decimal(row.get("value"))

                if row.get("kpi") and value is not None:
                    kpis.append((row["kpi"], value))

        if len(kpis) != 14:
            raise ValueError(
                f"Expected 14 Phase 3 KPI rows; received {len(kpis)}."
            )

        cur.executemany(
            """
            INSERT INTO staging.phase3_kpi_snapshot (kpi, value)
            VALUES (%s, %s)
            """,
            kpis,
        )

    return aggregate_count, len(kpis)


def _aggregate_query(dimension: str) -> str:
    join_sql, expression = AGGREGATE_SQL[dimension]

    return f"""
        SELECT
            {expression} AS dimension_value,
            COUNT(*)::BIGINT AS records,
            COALESCE(SUM(f.funded_amount), 0) AS funded_amnt_sum,

            COUNT(*) FILTER (
                WHERE s.status_name = 'Charged Off'
            )::BIGINT AS charged_off_count,

            COUNT(*) FILTER (
                WHERE s.status_name IN ('Fully Paid', 'Charged Off')
            )::BIGINT AS resolved_count

        FROM warehouse.fact_loan_snapshot f

        JOIN warehouse.dim_loan_status s
            USING (loan_status_key)

        {join_sql}

        GROUP BY {expression}
    """


def verify_database(report_dir: Path) -> dict[str, Any]:
    from psycopg.rows import dict_row

    report_dir.mkdir(parents=True, exist_ok=True)

    with _connect() as conn:

        with conn.cursor(row_factory=dict_row) as cur:

            cur.execute(
                """
                SELECT
                    (SELECT COUNT(*) FROM staging.loan_source)::BIGINT
                        AS staging_rows,

                    (SELECT COUNT(*) FROM warehouse.fact_loan_snapshot)::BIGINT
                        AS fact_rows,

                    (SELECT COUNT(DISTINCT loan_id)
                     FROM warehouse.fact_loan_snapshot)::BIGINT
                        AS unique_loan_ids,

                    (SELECT COUNT(*) FROM staging.phase3_kpi_snapshot)::BIGINT
                        AS kpi_rows,

                    (SELECT COUNT(*) FROM staging.phase3_aggregate_snapshot)::BIGINT
                        AS aggregate_rows
                """
            )

            counts = cur.fetchone()

            cur.execute(
                """
                SELECT *
                FROM analytics.vw_python_kpi_reconciliation
                ORDER BY kpi
                """
            )

            kpi_reconciliation = cur.fetchall()

            cur.execute(
                """
                SELECT dimension_name, dimension_value, payload
                FROM staging.phase3_aggregate_snapshot
                ORDER BY dimension_name, dimension_value
                """
            )

            snapshots = cur.fetchall()

            aggregate_reconciliation = []

            for snapshot in snapshots:

                dimension = snapshot["dimension_name"]

                cur.execute(
                    _aggregate_query(dimension)
                )

                actual_rows = cur.fetchall()

                actual_by_value = {
                    str(row["dimension_value"]): row
                    for row in actual_rows
                }

                actual = actual_by_value.get(
                    snapshot["dimension_value"]
                )

                expected = snapshot["payload"]

                expected_records = int(float(expected["records"]))

                expected_funded = _decimal(
                    expected.get("funded_amnt_sum")
                )

                expected_rate = _decimal(
                    expected.get("resolved_cohort_default_rate_pct")
                )

                actual_records = (
                    int(actual["records"]) if actual else -1
                )

                actual_funded = (
                    _decimal(actual["funded_amnt_sum"])
                    if actual else None
                )

                if actual:
                    resolved = int(actual["resolved_count"])
                    charged = int(actual["charged_off_count"])

                    actual_rate = (
                        Decimal(charged * 100) / Decimal(resolved)
                        if resolved else None
                    )
                else:
                    actual_rate = None

                count_match = actual_records == expected_records

                funded_match = (
                    expected_funded is not None
                    and actual_funded is not None
                    and abs(actual_funded - expected_funded)
                    <= Decimal("1.00")
                )

                if expected_rate is None:
                    rate_match = actual_rate is None
                else:
                    rate_match = (
                        actual_rate is not None
                        and abs(actual_rate - expected_rate)
                        <= Decimal("0.0001")
                    )

                matched = count_match and funded_match and rate_match

                aggregate_reconciliation.append({
                    "dimension_name": dimension,
                    "dimension_value": snapshot["dimension_value"],
                    "expected_records": expected_records,
                    "actual_records": actual_records,
                    "expected_funded_amount": str(expected_funded),
                    "actual_funded_amount": str(actual_funded),
                    "expected_default_rate_pct": str(expected_rate),
                    "actual_default_rate_pct": str(actual_rate),
                    "is_match": matched,
                })

    kpi_failures = [
        row for row in kpi_reconciliation
        if row["is_match"] is not True
    ]

    aggregate_failures = [
        row for row in aggregate_reconciliation
        if row["is_match"] is not True
    ]

    count_match = (
        counts["staging_rows"] == counts["fact_rows"]
    )

    unique_match = (
        counts["fact_rows"] == counts["unique_loan_ids"]
    )

    result = {
        "phase": 4,
        "status": "passed" if (
            count_match
            and unique_match
            and not kpi_failures
            and not aggregate_failures
            and len(kpi_reconciliation) == 14
            and len(aggregate_reconciliation) > 0
        ) else "failed",

        "database_counts": counts,

        "checks": {
            "staging_fact_row_count_match": count_match,
            "fact_loan_id_uniqueness": unique_match,
            "kpi_rows_checked": len(kpi_reconciliation),
            "kpi_rows_failed": len(kpi_failures),
            "aggregate_groups_checked": len(aggregate_reconciliation),
            "aggregate_groups_failed": len(aggregate_failures),
        },

        "kpi_mismatches": kpi_failures,
        "aggregate_mismatches": aggregate_failures[:100],
    }

    (report_dir / "phase4_reconciliation_report.json").write_text(
        json.dumps(result, indent=2, default=str),
        encoding="utf-8",
    )

    for name, rows in (
        ("phase4_kpi_reconciliation.csv", kpi_reconciliation),
        ("phase4_aggregate_reconciliation.csv", aggregate_reconciliation),
    ):

        if rows:
            with (report_dir / name).open(
                "w",
                encoding="utf-8",
                newline="",
            ) as handle:

                writer = csv.DictWriter(
                    handle,
                    fieldnames=list(rows[0].keys()),
                )

                writer.writeheader()
                writer.writerows(rows)

    print(json.dumps(result, indent=2, default=str))

    if result["status"] != "passed":
        raise RuntimeError(
            "Phase 4 reconciliation failed. Review the generated JSON report."
        )

    return result


def load_warehouse(
    input_path: Path,
    phase3_dir: Path,
    report_dir: Path,
) -> dict[str, Any]:

    input_path = input_path.resolve()
    phase3_dir = phase3_dir.resolve()
    report_dir = report_dir.resolve()

    check_source(input_path)

    summary_path = phase3_dir / "reports" / "phase3_summary.json"

    if not summary_path.is_file():
        raise FileNotFoundError(summary_path)

    expected_summary = json.loads(
        summary_path.read_text(encoding="utf-8")
    )

    expected_rows = int(expected_summary["rows_analyzed"])

    report_dir.mkdir(parents=True, exist_ok=True)

    print("Connecting to the LendScope 360 PostgreSQL database...")

    with _connect() as conn:

        print("Creating schemas and staging tables...")
        _execute_sql(conn, "001_staging_and_functions.sql")

        print("Creating warehouse dimensions and fact table...")
        _execute_sql(conn, "002_warehouse_tables.sql")

        print("Clearing previous Phase 4 staging and fact data...")

        conn.execute(
            """
            TRUNCATE TABLE
                staging.loan_source,
                staging.phase3_aggregate_snapshot,
                staging.phase3_kpi_snapshot,
                warehouse.fact_loan_snapshot
            RESTART IDENTITY
            """
        )

        print("Streaming the compressed Phase 3 loan dataset...")

        transferred = copy_source(conn, input_path)

        print(
            f"Transferred approximately {transferred:,} text characters."
        )

        source_count = conn.execute(
            "SELECT COUNT(*) FROM staging.loan_source"
        ).fetchone()[0]

        if source_count != expected_rows:
            raise RuntimeError(
                f"Expected {expected_rows:,} source rows; "
                f"staging contains {source_count:,}."
            )

        missing_ids = conn.execute(
            """
            SELECT COUNT(*)
            FROM staging.loan_source
            WHERE NULLIF(BTRIM(id), '') IS NULL
            """
        ).fetchone()[0]

        if missing_ids:
            raise RuntimeError(
                f"Staging contains {missing_ids:,} missing loan IDs."
            )

        duplicate_ids = conn.execute(
            """
            SELECT COUNT(*)
            FROM (
                SELECT id
                FROM staging.loan_source
                GROUP BY id
                HAVING COUNT(*) > 1
            ) duplicates
            """
        ).fetchone()[0]

        if duplicate_ids:
            raise RuntimeError(
                f"Staging contains {duplicate_ids:,} duplicate loan IDs."
            )

        aggregate_count, kpi_count = load_phase3_snapshots(
            conn,
            phase3_dir,
        )

        if aggregate_count == 0 or kpi_count != 14:
            raise RuntimeError("Phase 3 reconciliation snapshots are incomplete.")

        print(
            f"Loaded {aggregate_count:,} aggregate rows and "
            f"{kpi_count} portfolio KPIs."
        )

        print("Building dimensions and the warehouse fact table...")
        _execute_sql(conn, "003_build_warehouse.sql")

        print("Creating analytical views...")
        _execute_sql(conn, "004_analytics_views.sql")

        print("Creating indexes and updating planner statistics...")
        _execute_sql(conn, "005_indexes.sql")

    print("Running independent Python-to-SQL reconciliation...")

    result = verify_database(report_dir)

    result["input_file"] = input_path.name
    result["expected_source_rows"] = expected_rows
    result["phase3_aggregate_rows_loaded"] = aggregate_count
    result["phase3_kpi_rows_loaded"] = kpi_count

    (report_dir / "phase4_reconciliation_report.json").write_text(
        json.dumps(result, indent=2, default=str),
        encoding="utf-8",
    )

    print("PHASE 4 WAREHOUSE LOAD COMPLETED.")

    return result


def main() -> None:

    parser = argparse.ArgumentParser(
        description="LendScope 360 Phase 4 PostgreSQL warehouse."
    )

    sub = parser.add_subparsers(
        dest="command",
        required=True,
    )

    load_parser = sub.add_parser("load")

    load_parser.add_argument(
        "--input",
        type=Path,
        default=Path(
            "data/analytics/phase3/sql/fact_loans.csv.gz"
        ),
    )

    load_parser.add_argument(
        "--phase3-dir",
        type=Path,
        default=Path("data/analytics/phase3"),
    )

    load_parser.add_argument(
        "--report-dir",
        type=Path,
        default=Path("data/analytics/phase4/reports"),
    )

    verify_parser = sub.add_parser("verify")

    verify_parser.add_argument(
        "--report-dir",
        type=Path,
        default=Path("data/analytics/phase4/reports"),
    )

    args = parser.parse_args()

    if args.command == "load":
        load_warehouse(
            args.input,
            args.phase3_dir,
            args.report_dir,
        )

    elif args.command == "verify":
        verify_database(args.report_dir)


if __name__ == "__main__":
    main()