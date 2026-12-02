from __future__ import annotations

import csv
import gzip
import os
import sys
import uuid

from pathlib import Path

ROOT = Path.cwd()
SRC = ROOT / "src"

if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from lendscope.phase6.sql_export import COPY_COLUMNS


def patch_source_files() -> None:

    # Fix portfolio generator so future segmented datasets
    # include outcome_resolved in the correct position.
    portfolio_path = (
        ROOT / "src/lendscope/phase6/portfolio_intelligence.py"
    )

    portfolio = portfolio_path.read_text(
        encoding="utf-8-sig"
    )

    old_columns = (
        '        "observed_default_outcome",\n'
        '        "predicted_default_probability",'
    )

    new_columns = (
        '        "observed_default_outcome",\n'
        '        "outcome_resolved",\n'
        '        "predicted_default_probability",'
    )

    if old_columns in portfolio:
        portfolio = portfolio.replace(
            old_columns,
            new_columns,
            1,
        )
        portfolio_path.write_text(
            portfolio,
            encoding="utf-8",
        )
        print("Patched portfolio generator: outcome_resolved added.")

    elif new_columns in portfolio:
        print("Portfolio generator already contains outcome_resolved.")

    else:
        raise RuntimeError(
            "Could not safely locate portfolio generator column definition."
        )

    # Add CSV header validation to SQL exporter.
    exporter_path = (
        ROOT / "src/lendscope/phase6/sql_export.py"
    )

    exporter = exporter_path.read_text(
        encoding="utf-8-sig"
    )

    if "import csv\n" not in exporter:
        old_imports = "import argparse\nimport gzip\n"
        new_imports = "import argparse\nimport csv\nimport gzip\n"

        if old_imports not in exporter:
            raise RuntimeError(
                "Could not safely locate SQL exporter imports."
            )

        exporter = exporter.replace(
            old_imports,
            new_imports,
            1,
        )

    old_copy_section = (
        '    columns_sql = ", ".join(COPY_COLUMNS)\n\n'
        '    copy_sql = f"""\n'
    )

    new_copy_section = '''    # Reject positional schema mismatches before PostgreSQL COPY.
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
'''

    if old_copy_section in exporter:
        exporter = exporter.replace(
            old_copy_section,
            new_copy_section,
            1,
        )
        exporter_path.write_text(
            exporter,
            encoding="utf-8",
        )
        print("Patched SQL exporter: strict CSV column-order validation added.")

    elif "Segmented score CSV header does not match PostgreSQL COPY contract." in exporter:
        print("SQL exporter already has the strict column-order validation.")

    else:
        raise RuntimeError(
            "Could not safely locate PostgreSQL COPY section."
        )


def repair_segmented_file() -> dict:

    score_path = (
        ROOT / "data/processed/phase6/"
        "loan_level_risk_scores_segmented.csv.gz"
    )

    if not score_path.is_file():
        raise FileNotFoundError(score_path)

    expected_header = COPY_COLUMNS

    expected_header_without_boolean = [
        column
        for column in expected_header
        if column != "outcome_resolved"
    ]

    temporary_path = score_path.with_name(
        f".{score_path.name}.{uuid.uuid4().hex}.tmp.gz"
    )

    print("\nChecking existing segmented CSV header...")

    with gzip.open(
        score_path,
        "rt",
        encoding="utf-8",
        newline="",
    ) as source:

        reader = csv.reader(source)
        existing_header = next(reader, [])

    if existing_header == expected_header:
        print("Segmented CSV already matches SQL contract.")
        return {
            "status": "already_aligned",
            "rows": None,
            "columns": len(existing_header),
        }

    if existing_header != expected_header_without_boolean:
        raise RuntimeError(
            "Unexpected segmented CSV structure. "
            f"Expected {expected_header_without_boolean}; "
            f"received {existing_header}. "
            "No data file was modified."
        )

    observed_index = existing_header.index(
        "observed_default_outcome"
    )

    rows_written = 0
    resolved_count = 0
    unresolved_count = 0

    print("\nRepairing column alignment using streaming CSV transformation...")

    try:

        with gzip.open(
            score_path,
            "rt",
            encoding="utf-8",
            newline="",
        ) as source, gzip.open(
            temporary_path,
            "wt",
            encoding="utf-8",
            newline="",
            compresslevel=5,
        ) as destination:

            reader = csv.reader(source)
            writer = csv.writer(destination)

            source_header = next(reader)

            repaired_header = (
                source_header[:observed_index + 1]
                + ["outcome_resolved"]
                + source_header[observed_index + 1:]
            )

            if repaired_header != expected_header:
                raise RuntimeError(
                    "Generated column order does not match SQL contract."
                )

            writer.writerow(repaired_header)

            for row in reader:

                if len(row) != len(source_header):
                    raise RuntimeError(
                        f"Malformed source row at record {rows_written + 1}: "
                        f"expected {len(source_header)} columns, "
                        f"received {len(row)}."
                    )

                observed = row[observed_index].strip().lower()

                if observed in {"", "nan", "<na>", "none", "null"}:
                    outcome_resolved = "false"
                    unresolved_count += 1
                else:
                    try:
                        observed_value = float(observed)
                    except ValueError as exc:
                        raise RuntimeError(
                            f"Unexpected observed outcome: {observed!r}"
                        ) from exc

                    if observed_value not in (0.0, 1.0):
                        raise RuntimeError(
                            f"Observed outcome must be 0 or 1, got {observed!r}."
                        )

                    outcome_resolved = "true"
                    resolved_count += 1

                repaired_row = (
                    row[:observed_index + 1]
                    + [outcome_resolved]
                    + row[observed_index + 1:]
                )

                writer.writerow(repaired_row)

                rows_written += 1

                if rows_written % 500_000 == 0:
                    print(
                        f"Repaired {rows_written:,} records...",
                        flush=True,
                    )

        print("\nVerifying repaired temporary file...")

        verified_rows = 0

        with gzip.open(
            temporary_path,
            "rt",
            encoding="utf-8",
            newline="",
        ) as handle:

            reader = csv.reader(handle)

            repaired_header = next(reader, [])

            if repaired_header != expected_header:
                raise RuntimeError(
                    "Temporary file header verification failed."
                )

            for row in reader:

                if len(row) != len(expected_header):
                    raise RuntimeError(
                        f"Repaired row {verified_rows + 1} has "
                        f"{len(row)} columns instead of {len(expected_header)}."
                    )

                verified_rows += 1

        if verified_rows != rows_written:
            raise RuntimeError(
                "Temporary file row count verification failed."
            )

        if verified_rows != 2_260_701:
            raise RuntimeError(
                f"Expected 2,260,701 records, got {verified_rows:,}."
            )

        if resolved_count + unresolved_count != verified_rows:
            raise RuntimeError(
                "Resolved/unresolved outcome reconciliation failed."
            )

        # Replace original only after all checks pass.
        os.replace(
            temporary_path,
            score_path,
        )

    finally:
        temporary_path.unlink(missing_ok=True)

    return {
        "status": "repaired_and_verified",
        "rows": verified_rows,
        "columns": len(expected_header),
        "resolved_outcomes": resolved_count,
        "unresolved_outcomes": unresolved_count,
        "inserted_column": "outcome_resolved",
        "header_matches_sql_copy_contract": True,
    }


def main() -> None:

    print("[1/3] Patching Phase 6 source code...")
    patch_source_files()

    print("\n[2/3] Repairing existing segmented scoring file...")
    result = repair_segmented_file()

    print("\n[3/3] Final repair report:")
    print(result)

    print("\nPHASE 6 SQL COLUMN ALIGNMENT VERIFIED")


if __name__ == "__main__":
    main()
