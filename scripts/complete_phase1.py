from __future__ import annotations

import os
import subprocess
import sys
import textwrap
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

FILES = {

"src/lendscope/schema.py": r'''
import csv
import gzip
import re
from pathlib import Path


def normalize_column_name(name: object) -> str:
    value = str(name).strip().lower()
    value = re.sub(r"[\s\-]+", "_", value)
    value = re.sub(r"[^a-z0-9_]", "", value)
    return re.sub(r"_+", "_", value).strip("_")


def read_header(path: Path) -> list[str]:
    opener = gzip.open if str(path).lower().endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8-sig", newline="") as f:
        try:
            return next(csv.reader(f))
        except StopIteration as exc:
            raise ValueError("CSV contains no header.") from exc


def inspect_header(path: Path) -> dict:
    raw = read_header(Path(path))
    normalized = [normalize_column_name(c) for c in raw]

    collisions = {}
    for index, name in enumerate(normalized):
        if name:
            collisions.setdefault(name, []).append(index)

    collisions = {
        name: indexes
        for name, indexes in collisions.items()
        if len(indexes) > 1
    }

    blank = [
        i for i, name in enumerate(normalized)
        if not name
    ]

    return {
        "raw_columns": raw,
        "normalized_columns": normalized,
        "blank_positions": blank,
        "collisions": collisions,
        "valid": not blank and not collisions,
    }
''',

"src/lendscope/io.py": r'''
from pathlib import Path

import pandas as pd


def validate_input_path(path: Path) -> Path:
    path = Path(path)

    if not path.is_file():
        raise FileNotFoundError(f"Input file not found: {path}")

    if not (
        path.name.lower().endswith(".csv")
        or path.name.lower().endswith(".csv.gz")
    ):
        raise ValueError("Expected CSV or CSV.GZ input.")

    return path


def iter_csv_chunks(path: Path, chunksize: int = 100_000):
    path = validate_input_path(path)

    if chunksize < 1:
        raise ValueError("chunksize must be positive.")

    yield from pd.read_csv(
        path,
        compression="infer",
        chunksize=chunksize,
        low_memory=False,
        encoding="utf-8-sig",
    )
''',

"src/lendscope/duplicates.py": r'''
import sqlite3
from pathlib import Path

import pandas as pd


class DuplicateTracker:
    """Disk-backed duplicate tracker for large CSV datasets."""

    def __init__(self, database_path: Path):
        self.connection = sqlite3.connect(database_path)

        self.connection.execute(
            "CREATE TABLE rows (fingerprint TEXT PRIMARY KEY)"
        )

        self.connection.execute(
            """
            CREATE TABLE loan_ids (
                loan_id TEXT PRIMARY KEY,
                occurrences INTEGER NOT NULL
            )
            """
        )

        self.rows_seen = 0
        self.duplicate_rows = 0
        self.connection.commit()

    def add(self, frame: pd.DataFrame) -> None:
        if frame.empty:
            return

        canonical = frame.astype("string").fillna("<NULL>")

        hashes = pd.util.hash_pandas_object(
            canonical,
            index=False,
        ).to_numpy(dtype="uint64")

        fingerprints = [
            (f"{int(value):016x}",)
            for value in hashes
        ]

        before = self.connection.total_changes

        self.connection.executemany(
            "INSERT OR IGNORE INTO rows VALUES (?)",
            fingerprints,
        )

        inserted = self.connection.total_changes - before

        self.duplicate_rows += len(frame) - inserted
        self.rows_seen += len(frame)

        if "id" in frame.columns:
            ids = frame["id"].dropna().astype("string")

            self.connection.executemany(
                """
                INSERT INTO loan_ids VALUES (?, 1)
                ON CONFLICT(loan_id)
                DO UPDATE SET occurrences = occurrences + 1
                """,
                [(str(value),) for value in ids],
            )

        self.connection.commit()

    def summary(self) -> dict:
        unique_ids = self.connection.execute(
            "SELECT COUNT(*) FROM loan_ids"
        ).fetchone()[0]

        duplicate_groups = self.connection.execute(
            "SELECT COUNT(*) FROM loan_ids WHERE occurrences > 1"
        ).fetchone()[0]

        duplicate_id_rows = self.connection.execute(
            """
            SELECT COALESCE(SUM(occurrences - 1), 0)
            FROM loan_ids
            WHERE occurrences > 1
            """
        ).fetchone()[0]

        return {
            "rows_fingerprinted": self.rows_seen,
            "duplicate_rows": self.duplicate_rows,
            "unique_row_fingerprints": (
                self.rows_seen - self.duplicate_rows
            ),
            "unique_loan_ids": unique_ids,
            "duplicate_loan_id_groups": duplicate_groups,
            "duplicate_loan_id_rows": duplicate_id_rows,
            "method": "pandas 64-bit row fingerprint",
        }

    def export_duplicate_ids(self, output_path: Path) -> None:
        frame = pd.read_sql_query(
            """
            SELECT loan_id, occurrences
            FROM loan_ids
            WHERE occurrences > 1
            ORDER BY occurrences DESC
            """,
            self.connection,
        )

        frame.to_csv(output_path, index=False)

    def close(self) -> None:
        self.connection.close()
''',

"src/lendscope/validation.py": r'''
from collections import Counter

import pandas as pd


def validate_chunk(frame: pd.DataFrame) -> Counter:
    results = Counter()

    numeric_columns = [
        "loan_amnt",
        "funded_amnt",
        "int_rate",
        "annual_inc",
        "dti",
        "revol_util",
        "fico_range_low",
        "fico_range_high",
    ]

    numeric = {}

    for column in numeric_columns:
        if column in frame.columns:
            numeric[column] = pd.to_numeric(
                frame[column],
                errors="coerce",
            )

    rules = {
        "loan_amnt_nonpositive": (
            "loan_amnt",
            lambda x: x <= 0,
        ),
        "funded_amnt_nonpositive": (
            "funded_amnt",
            lambda x: x <= 0,
        ),
        "interest_rate_outside_0_100": (
            "int_rate",
            lambda x: (x < 0) | (x > 100),
        ),
        "annual_income_negative": (
            "annual_inc",
            lambda x: x < 0,
        ),
        "dti_outside_0_100": (
            "dti",
            lambda x: (x < 0) | (x > 100),
        ),
        "revol_util_outside_0_100": (
            "revol_util",
            lambda x: (x < 0) | (x > 100),
        ),
        "fico_low_outside_300_850": (
            "fico_range_low",
            lambda x: (x < 300) | (x > 850),
        ),
        "fico_high_outside_300_850": (
            "fico_range_high",
            lambda x: (x < 300) | (x > 850),
        ),
    }

    for rule, (column, predicate) in rules.items():
        if column in numeric:
            results[rule] += int(
                predicate(numeric[column]).fillna(False).sum()
            )

    low = numeric.get("fico_range_low")
    high = numeric.get("fico_range_high")

    if low is not None and high is not None:
        results["fico_range_inverted"] += int(
            (low > high).fillna(False).sum()
        )

    if "id" in frame.columns:
        results["loan_id_missing"] += int(
            frame["id"].isna().sum()
        )

    return results


DESCRIPTIONS = {
    "loan_amnt_nonpositive": "Loan amount must be positive.",
    "funded_amnt_nonpositive": "Funded amount must be positive.",
    "interest_rate_outside_0_100": "Interest rate outside broad bounds.",
    "annual_income_negative": "Negative annual income.",
    "dti_outside_0_100": "DTI requires source-aware review.",
    "revol_util_outside_0_100": "Revolving utilization requires review.",
    "fico_low_outside_300_850": "FICO lower bound outside broad limits.",
    "fico_high_outside_300_850": "FICO upper bound outside broad limits.",
    "fico_range_inverted": "Lower FICO bound exceeds upper bound.",
    "loan_id_missing": "Loan identifier missing.",
}
''',

"src/lendscope/outliers.py": r'''
import numpy as np
import pandas as pd


class NumericReservoir:
    """Bounded-memory sampling for approximate outlier diagnostics."""

    def __init__(
        self,
        columns: list[str],
        capacity: int = 50_000,
        seed: int = 42,
    ):
        if capacity < 100:
            raise ValueError("capacity must be at least 100.")

        self.capacity = capacity
        self.rng = np.random.default_rng(seed)

        self.samples = {
            column: []
            for column in columns
        }

        self.seen = {
            column: 0
            for column in columns
        }

    def add(self, frame: pd.DataFrame) -> None:
        for column in self.samples:
            if column not in frame.columns:
                continue

            values = pd.to_numeric(
                frame[column],
                errors="coerce",
            ).dropna().to_numpy(dtype="float64")

            values = values[np.isfinite(values)]

            sample = self.samples[column]

            for value in values:
                self.seen[column] += 1

                if len(sample) < self.capacity:
                    sample.append(float(value))
                    continue

                position = self.rng.integers(
                    0,
                    self.seen[column],
                )

                if position < self.capacity:
                    sample[position] = float(value)

    def report(self) -> list[dict]:
        rows = []

        for column, sample in self.samples.items():
            if not sample:
                continue

            values = np.asarray(sample)

            q1, median, q3 = np.quantile(
                values,
                [0.25, 0.50, 0.75],
            )

            iqr = q3 - q1
            lower = q1 - 1.5 * iqr
            upper = q3 + 1.5 * iqr

            flagged = (
                (values < lower)
                | (values > upper)
            )

            rows.append({
                "column": column,
                "sample_size": len(values),
                "population_values_seen": self.seen[column],
                "sample_q1": float(q1),
                "sample_median": float(median),
                "sample_q3": float(q3),
                "sample_iqr": float(iqr),
                "lower_fence": float(lower),
                "upper_fence": float(upper),
                "sample_outlier_count": int(flagged.sum()),
                "sample_outlier_pct": float(flagged.mean() * 100),
                "method": "Approximate Tukey IQR",
            })

        return rows
''',

"src/lendscope/audit.py": r'''
import json
import tempfile
from collections import defaultdict
from pathlib import Path

import pandas as pd

from lendscope.duplicates import DuplicateTracker
from lendscope.io import iter_csv_chunks
from lendscope.outliers import NumericReservoir
from lendscope.schema import inspect_header
from lendscope.validation import validate_chunk, DESCRIPTIONS


OUTLIER_COLUMNS = [
    "loan_amnt",
    "funded_amnt",
    "int_rate",
    "installment",
    "annual_inc",
    "dti",
    "fico_range_low",
    "fico_range_high",
    "revol_bal",
    "revol_util",
]


def run_audit(
    input_path: Path,
    output_dir: Path,
    chunksize: int = 100_000,
    sample_size: int = 50_000,
    max_categories: int = 1_000,
) -> dict:

    input_path = Path(input_path)
    output_dir = Path(output_dir)

    if chunksize < 1:
        raise ValueError("chunksize must be positive.")

    if sample_size < 100:
        raise ValueError("sample_size must be at least 100.")

    output_dir.mkdir(parents=True, exist_ok=True)

    header = inspect_header(input_path)

    if not header["valid"]:
        raise ValueError(
            "Source contains blank or duplicate normalized columns."
        )

    columns = header["raw_columns"]

    rows = 0
    missing = {c: 0 for c in columns}
    numeric = {}
    dtypes = {}
    dtype_variants = defaultdict(set)

    categories = {}
    capped = set()

    validation = defaultdict(int)

    reservoir = NumericReservoir(
        OUTLIER_COLUMNS,
        capacity=sample_size,
    )

    with tempfile.NamedTemporaryFile(
        prefix="lendscope_",
        suffix=".sqlite3",
        dir=output_dir,
        delete=False,
    ) as handle:
        database = Path(handle.name)

    tracker = DuplicateTracker(database)

    try:
        for chunk in iter_csv_chunks(input_path, chunksize):
            if list(chunk.columns) != columns:
                raise ValueError("Column mismatch during CSV reading.")

            rows += len(chunk)

            for column in columns:
                series = chunk[column]

                dtypes.setdefault(column, str(series.dtype))
                dtype_variants[column].add(str(series.dtype))

                missing[column] += int(series.isna().sum())

                values = pd.to_numeric(
                    series,
                    errors="coerce",
                ) if pd.api.types.is_numeric_dtype(series) else None

                if values is not None:
                    values = values.dropna()

                    if not values.empty:
                        stats = numeric.setdefault(
                            column,
                            {
                                "min": float(values.min()),
                                "max": float(values.max()),
                                "sum": 0.0,
                                "count": 0,
                            },
                        )

                        stats["min"] = min(
                            stats["min"],
                            float(values.min()),
                        )

                        stats["max"] = max(
                            stats["max"],
                            float(values.max()),
                        )

                        stats["sum"] += float(values.sum())
                        stats["count"] += int(values.count())

                elif column not in capped:
                    current = categories.setdefault(
                        column,
                        set(),
                    )

                    current.update(
                        series.dropna().astype("string").unique()
                    )

                    if len(current) > max_categories:
                        capped.add(column)
                        categories.pop(column, None)

            for rule, count in validate_chunk(chunk).items():
                validation[rule] += count

            reservoir.add(chunk)
            tracker.add(chunk)

        if rows == 0:
            raise ValueError("CSV has no data records.")

        profiles = []

        for column in columns:
            stats = numeric.get(column)

            if column in capped:
                distinct = f">{max_categories} (capped)"
            elif column in categories:
                distinct = len(categories[column])
            else:
                distinct = None

            profiles.append({
                "column": column,
                "dtype_first_chunk": dtypes[column],
                "dtypes_observed": ";".join(
                    sorted(dtype_variants[column])
                ),
                "dtype_changed": len(dtype_variants[column]) > 1,
                "missing_count": missing[column],
                "missing_pct": round(
                    missing[column] * 100 / rows,
                    4,
                ),
                "numeric_min": stats["min"] if stats else None,
                "numeric_max": stats["max"] if stats else None,
                "numeric_mean": (
                    stats["sum"] / stats["count"]
                    if stats and stats["count"]
                    else None
                ),
                "distinct_values_observed": distinct,
            })

        profile_frame = pd.DataFrame(profiles)

        profile_frame.to_csv(
            output_dir / "column_profile.csv",
            index=False,
        )

        missing_frame = pd.DataFrame([
            {
                "column": column,
                "missing_count": missing[column],
                "missing_pct": round(
                    missing[column] * 100 / rows,
                    4,
                ),
            }
            for column in columns
        ]).sort_values(
            ["missing_pct", "column"],
            ascending=[False, True],
        )

        missing_frame.to_csv(
            output_dir / "missing_values.csv",
            index=False,
        )

        duplicate_summary = tracker.summary()

        with open(
            output_dir / "duplicate_summary.json",
            "w",
            encoding="utf-8",
        ) as file:
            json.dump(duplicate_summary, file, indent=2)

        tracker.export_duplicate_ids(
            output_dir / "duplicate_loan_ids.csv"
        )

        outlier_rows = reservoir.report()

        pd.DataFrame(outlier_rows).to_csv(
            output_dir / "outlier_diagnostics.csv",
            index=False,
        )

        validation_rows = [
            {
                "rule": rule,
                "records_flagged": count,
                "interpretation": DESCRIPTIONS.get(rule, ""),
            }
            for rule, count in sorted(validation.items())
        ]

        pd.DataFrame(validation_rows).to_csv(
            output_dir / "validation_issues.csv",
            index=False,
        )

        dtype_rows = [
            {
                "column": column,
                "dtypes_observed": ";".join(sorted(values)),
            }
            for column, values in dtype_variants.items()
            if len(values) > 1
        ]

        pd.DataFrame(
            dtype_rows,
            columns=["column", "dtypes_observed"],
        ).to_csv(
            output_dir / "dtype_consistency.csv",
            index=False,
        )

        summary = {
            "source_file": input_path.name,
            "row_count": rows,
            "column_count": len(columns),
            "chunksize": chunksize,
            "duplicate_analysis": duplicate_summary,
            "validation_rules": len(validation_rows),
            "schema_valid": True,
            "outlier_method": "Bounded deterministic reservoir sample",
            "notes": [
                "Raw source is not modified.",
                "Missing values are not automatically imputed.",
                "Outlier values are not removed.",
                "Categorical cardinality is capped.",
                "Duplicate row hashes use 64-bit fingerprints.",
                "Financial validation is diagnostic, not destructive.",
                "Approval rate cannot be determined from accepted-loan data alone.",
            ],
        }

        with open(
            output_dir / "dataset_summary.json",
            "w",
            encoding="utf-8",
        ) as file:
            json.dump(summary, file, indent=2)

        report = [
            "# LendScope 360 — Data Audit Report",
            "",
            f"Rows scanned: {rows:,}",
            f"Columns: {len(columns)}",
            "",
            "## Highest missingness",
            "",
            missing_frame.head(25).to_string(index=False),
            "",
            "## Duplicate diagnostics",
            "",
            json.dumps(duplicate_summary, indent=2),
            "",
            "## Validation flags",
            "",
            pd.DataFrame(validation_rows).to_string(index=False),
            "",
            "## Interpretation",
            "",
            "- No records are automatically deleted.",
            "- Missing values are not blanket-imputed.",
            "- Outliers are reported, not removed.",
            "- Financial boundary values require source-aware review.",
            "- Post-origination outcome fields are not origination-time predictors.",
        ]

        (output_dir / "audit_report.md").write_text(
            "\n".join(report),
            encoding="utf-8",
        )

        return summary

    finally:
        tracker.close()

        database.unlink(missing_ok=True)
        Path(str(database) + "-wal").unlink(missing_ok=True)
        Path(str(database) + "-shm").unlink(missing_ok=True)
''',

"src/lendscope/preprocessing.py": r'''
import json
import os
import uuid
from pathlib import Path

import pandas as pd

from lendscope.io import iter_csv_chunks
from lendscope.schema import inspect_header, normalize_column_name


DATE_COLUMNS = {
    "issue_d",
    "earliest_cr_line",
    "last_pymnt_d",
    "next_pymnt_d",
    "last_credit_pull_d",
    "hardship_start_date",
    "hardship_end_date",
    "payment_plan_start_date",
    "debt_settlement_flag_date",
    "settlement_date",
}

MISSING_TOKENS = {
    "",
    "nan",
    "none",
    "null",
    "<na>",
}


def clean_chunk(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()

    normalized = [
        normalize_column_name(c)
        for c in result.columns
    ]

    if len(set(normalized)) != len(normalized):
        raise ValueError("Column normalization produced duplicates.")

    if any(not c for c in normalized):
        raise ValueError("Column normalization produced blank names.")

    result.columns = normalized

    for column in result.select_dtypes(
        include=["object", "string"]
    ).columns:

        values = result[column].astype("string").str.strip()

        result[column] = values.mask(
            values.str.lower().isin(MISSING_TOKENS),
            pd.NA,
        )

    for column in DATE_COLUMNS.intersection(result.columns):
        original = result[column].astype("string")

        parsed = pd.to_datetime(
            original,
            format="%b-%Y",
            errors="coerce",
        )

        fallback = parsed.isna() & original.notna()

        if fallback.any():
            parsed.loc[fallback] = pd.to_datetime(
                original.loc[fallback],
                errors="coerce",
            )

        result[column] = parsed

    return result


def run_preprocessing(
    input_path: Path,
    output_path: Path,
    chunksize: int = 100_000,
) -> dict:

    input_path = Path(input_path)
    output_path = Path(output_path)

    if input_path.resolve() == output_path.resolve():
        raise ValueError("Cannot overwrite raw input.")

    if chunksize < 1:
        raise ValueError("chunksize must be positive.")

    header = inspect_header(input_path)

    if not header["valid"]:
        raise ValueError("Invalid or duplicate source column names.")

    output_path.parent.mkdir(parents=True, exist_ok=True)

    temporary = output_path.with_name(
        f".{output_path.stem}.{uuid.uuid4().hex}.tmp"
        + (".gz" if output_path.name.lower().endswith(".gz") else output_path.suffix)
    )

    rows_read = 0
    rows_written = 0
    chunks = 0
    invalid_dates = {}

    try:
        for chunk in iter_csv_chunks(input_path, chunksize):
            clean = clean_chunk(chunk)

            rows_read += len(chunk)
            rows_written += len(clean)
            chunks += 1

            for column in DATE_COLUMNS.intersection(clean.columns):
                original = chunk[column].astype("string").str.strip()

                invalid = (
                    clean[column].isna()
                    & original.notna()
                    & ~original.str.lower().isin(MISSING_TOKENS)
                )

                invalid_dates[column] = (
                    invalid_dates.get(column, 0)
                    + int(invalid.sum())
                )

            clean.to_csv(
                temporary,
                mode="w" if chunks == 1 else "a",
                header=chunks == 1,
                index=False,
                date_format="%Y-%m-%d",
                compression=(
                    "gzip"
                    if output_path.name.lower().endswith(".gz")
                    else None
                ),
            )

        if chunks == 0:
            raise ValueError("Input contains no data rows.")

        if rows_read != rows_written:
            raise RuntimeError("Input/output row reconciliation failed.")

        os.replace(temporary, output_path)

        result = {
            "source_file": input_path.name,
            "output_file": output_path.name,
            "rows_read": rows_read,
            "rows_written": rows_written,
            "row_count_reconciled": rows_read == rows_written,
            "chunks_processed": chunks,
            "chunksize": chunksize,
            "invalid_dates": invalid_dates,
            "transformations": [
                "Column names normalized",
                "Text values trimmed",
                "Blank text tokens converted to missing",
                "Selected Lending Club dates parsed",
                "No rows deleted",
                "No blanket imputation",
                "No automatic outlier removal",
            ],
        }

        with open(
            Path(str(output_path) + ".summary.json"),
            "w",
            encoding="utf-8",
        ) as file:
            json.dump(result, file, indent=2)

        return result

    finally:
        temporary.unlink(missing_ok=True)
''',

"src/lendscope/cli.py": r'''
import argparse
from pathlib import Path

from lendscope.audit import run_audit
from lendscope.preprocessing import run_preprocessing


def main():
    parser = argparse.ArgumentParser(
        prog="lendscope",
        description="LendScope 360 data audit and preprocessing",
    )

    commands = parser.add_subparsers(
        dest="command",
        required=True,
    )

    audit = commands.add_parser("audit")

    audit.add_argument("--input", type=Path, required=True)
    audit.add_argument("--output-dir", type=Path, required=True)
    audit.add_argument("--chunksize", type=int, default=100_000)
    audit.add_argument("--sample-size", type=int, default=50_000)

    preprocess = commands.add_parser("preprocess")

    preprocess.add_argument("--input", type=Path, required=True)
    preprocess.add_argument("--output", type=Path, required=True)
    preprocess.add_argument("--chunksize", type=int, default=100_000)

    args = parser.parse_args()

    if args.command == "audit":
        result = run_audit(
            args.input,
            args.output_dir,
            args.chunksize,
            args.sample_size,
        )

        print(
            f"Audit complete: {result['row_count']:,} rows "
            f"x {result['column_count']} columns"
        )

        print("Reports:", args.output_dir.resolve())

    else:
        result = run_preprocessing(
            args.input,
            args.output,
            args.chunksize,
        )

        print(
            f"Preprocessing complete: "
            f"{result['rows_written']:,} rows"
        )

        print(
            "Row reconciliation:",
            result["row_count_reconciled"],
        )


if __name__ == "__main__":
    main()
''',

"tests/test_phase1.py": r'''
import pandas as pd
import pytest

from lendscope.schema import normalize_column_name, inspect_header
from lendscope.preprocessing import clean_chunk, run_preprocessing
from lendscope.validation import validate_chunk
from lendscope.duplicates import DuplicateTracker
from lendscope.audit import run_audit
from lendscope.outliers import NumericReservoir


def test_normalize_column():
    assert normalize_column_name("Loan Amount-USD") == "loan_amount_usd"


def test_header_collision(tmp_path):
    source = tmp_path / "bad.csv"

    source.write_text(
        "Loan Amount,loan-amount\n100,200\n",
        encoding="utf-8",
    )

    assert inspect_header(source)["valid"] is False


def test_clean_chunk():
    frame = pd.DataFrame({
        "Loan Amount": [100],
        "Loan-Status": [" Fully Paid "],
        "Purpose": ["nan"],
    })

    result = clean_chunk(frame)

    assert list(result.columns) == [
        "loan_amount",
        "loan_status",
        "purpose",
    ]

    assert result.loc[0, "loan_status"] == "Fully Paid"
    assert pd.isna(result.loc[0, "purpose"])


def test_validation():
    frame = pd.DataFrame({
        "loan_amnt": [100, 0],
        "funded_amnt": [100, 10],
        "int_rate": [10, 105],
        "annual_inc": [50000, -2],
    })

    result = validate_chunk(frame)

    assert result["loan_amnt_nonpositive"] == 1
    assert result["interest_rate_outside_0_100"] == 1
    assert result["annual_income_negative"] == 1


def test_duplicate_tracking(tmp_path):
    tracker = DuplicateTracker(tmp_path / "test.sqlite3")

    try:
        tracker.add(
            pd.DataFrame({
                "id": [1, 2],
                "amount": [100, 200],
            })
        )

        tracker.add(
            pd.DataFrame({
                "id": [2, 3],
                "amount": [200, 300],
            })
        )

        result = tracker.summary()

        assert result["duplicate_rows"] == 1
        assert result["duplicate_loan_id_groups"] == 1

    finally:
        tracker.close()


def test_outlier_reservoir():
    reservoir = NumericReservoir(
        ["loan_amnt"],
        capacity=100,
    )

    reservoir.add(
        pd.DataFrame({
            "loan_amnt": range(200),
        })
    )

    assert len(reservoir.report()) == 1


def test_audit_pipeline(tmp_path):
    source = tmp_path / "sample.csv.gz"

    pd.DataFrame({
        "id": [1, 2, 2, 4],
        "loan_amnt": [100, 200, 200, 1000],
        "funded_amnt": [100, 200, 200, 900],
        "int_rate": [10, 12, 12, 15],
        "grade": ["A", "B", "B", "C"],
    }).to_csv(
        source,
        index=False,
        compression="gzip",
    )

    result = run_audit(
        source,
        tmp_path / "audit",
        chunksize=2,
        sample_size=100,
    )

    assert result["row_count"] == 4
    assert result["duplicate_analysis"]["duplicate_rows"] == 1


def test_preprocessing_pipeline(tmp_path):
    source = tmp_path / "source.csv.gz"

    pd.DataFrame({
        "id": [1, 2, 3],
        "Loan Status": [
            "Current",
            "Fully Paid",
            "Charged Off",
        ],
    }).to_csv(
        source,
        index=False,
        compression="gzip",
    )

    output = tmp_path / "cleaned.csv.gz"

    result = run_preprocessing(
        source,
        output,
        chunksize=2,
    )

    assert result["rows_read"] == 3
    assert result["rows_written"] == 3
    assert result["row_count_reconciled"]

    assert len(
        pd.read_csv(output, compression="gzip")
    ) == 3
''',

"docs/PHASE1_IMPLEMENTATION.md": r'''
# LendScope 360 – Phase 1 Implementation

## Components

- Chunked CSV/GZIP ingestion
- Source header validation
- Missing-value profiling
- Numeric profiling
- Bounded categorical cardinality
- Duplicate row fingerprint tracking
- Duplicate loan ID tracking
- Financial-domain validation
- Approximate IQR outlier diagnostics
- Conservative preprocessing
- Atomic output replacement
- Row-count reconciliation
- Automated tests

## Safety policies

1. Raw data is never overwritten.
2. Missing values are not blanket-imputed.
3. Outliers are not automatically deleted.
4. DTI and utilization boundary values are flagged for review.
5. Accepted-only loans do not support an approval-rate denominator.
6. Payment and terminal-outcome fields are not origination-time predictors.

## Duplicate method

Full-row duplicates are identified through pandas 64-bit row fingerprints stored in SQLite. This has a very small but non-zero hash collision risk.

Loan ID duplicates are tracked independently.

## Outlier method

A bounded reservoir sample is used to estimate quartiles and Tukey fences. Results are approximate sample diagnostics, not exact population quantiles.

## Data outputs

- dataset_summary.json
- column_profile.csv
- missing_values.csv
- duplicate_summary.json
- duplicate_loan_ids.csv
- validation_issues.csv
- outlier_diagnostics.csv
- dtype_consistency.csv
- audit_report.md
''',

"docs/PHASE_PLAN.md": r'''
# LendScope 360 – Agreed 10-Phase Roadmap

1. Python Data Audit & Preprocessing Foundation.
2. Advanced Data Cleaning & Financial Feature Engineering.
3. Exploratory Data Analysis & Financial Portfolio Analytics.
4. SQL Data Warehouse & Analytics Layer.
5. Scikit-learn Credit Risk Modelling.
6. Batch Scoring & Risk Analytics Data Products.
7. Power BI Semantic Model & Four-Page Dashboard.
8. Core Power BI Dashboard Development.
9. Insights & Scenario Analysis.
10. End-to-End Validation, Deployment & GitHub Portfolio Delivery.

## Cross-phase rules

- Raw source files remain unchanged.
- Accepted-only loans do not provide a valid approval-rate denominator.
- Do not claim NPA or 90+ DPD without defensible delinquency history.
- Prevent target leakage from post-origination outcomes.
- Separate observed, estimated, modelled and hypothetical values.
- Do not claim ECL without defensible PD, LGD, EAD, horizon and assumptions.
''',

"scripts/verify_phase1.ps1": r'''
$ErrorActionPreference = "Stop"

$Python = ".\.venv\Scripts\python.exe"

if (-not (Test-Path $Python)) {
    throw "Virtual environment was not found."
}

$env:PYTHONPATH = (Resolve-Path ".\src").Path

Write-Host "`n1. CLI verification"

& $Python -m lendscope --help

if ($LASTEXITCODE -ne 0) {
    throw "CLI check failed."
}

Write-Host "`n2. Automated tests"

& $Python -m pytest -q

if ($LASTEXITCODE -ne 0) {
    throw "Automated tests failed."
}

Write-Host "`n3. Full dataset audit"

& $Python -m lendscope audit `
    --input ".\data\raw\lending_club\accepted_2007_to_2018Q4.csv.gz" `
    --output-dir ".\data\reports\phase1_complete" `
    --chunksize 100000

if ($LASTEXITCODE -ne 0) {
    throw "Full audit failed."
}

Write-Host "`n4. Full preprocessing"

& $Python -m lendscope preprocess `
    --input ".\data\raw\lending_club\accepted_2007_to_2018Q4.csv.gz" `
    --output ".\data\processed\accepted_loans_cleaned.csv.gz" `
    --chunksize 100000

if ($LASTEXITCODE -ne 0) {
    throw "Preprocessing failed."
}

Write-Host "`nPHASE 1 VALIDATION COMMANDS COMPLETED."
'''
}


def write_files() -> None:
    for relative, content in FILES.items():
        target = ROOT / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            textwrap.dedent(content).lstrip(),
            encoding="utf-8",
        )

    print(f"Created {len(FILES)} project files.")


def run_tests() -> None:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT / "src")

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-q",
        ],
        cwd=ROOT,
        env=env,
    )

    if result.returncode != 0:
        raise RuntimeError("Automated tests failed.")

    print("Automated tests passed.")


def create_zip() -> Path:
    destination = ROOT / "dist"
    destination.mkdir(exist_ok=True)

    archive_path = destination / "LendScope360_Phase1_Complete.zip"

    include_paths = [
        "src",
        "tests",
        "docs",
        "scripts",
        "README.md",
        "requirements.txt",
        "pyproject.toml",
    ]

    with zipfile.ZipFile(
        archive_path,
        "w",
        compression=zipfile.ZIP_DEFLATED,
        compresslevel=6,
    ) as archive:

        for item in include_paths:
            path = ROOT / item

            if not path.exists():
                continue

            if path.is_file():
                archive.write(path, Path(item))
                continue

            for file in path.rglob("*"):
                if not file.is_file():
                    continue

                if any(
                    part in {
                        "__pycache__",
                        ".pytest_cache",
                    }
                    for part in file.parts
                ):
                    continue

                archive.write(
                    file,
                    file.relative_to(ROOT),
                )

    return archive_path


def main() -> None:
    branch = subprocess.run(
        ["git", "branch", "--show-current"],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )

    if branch.returncode == 0:
        current_branch = branch.stdout.strip()

        if current_branch != "phase1-audit-upgrade":
            raise RuntimeError(
                "Switch to phase1-audit-upgrade before applying this upgrade."
            )

    print("=" * 65)
    print("LENDSCOPE 360 – PHASE 1 UPGRADE")
    print("=" * 65)

    write_files()

    run_tests()

    archive = create_zip()

    print("\nPhase 1 source package created:")
    print(archive)
    print(f"Size: {archive.stat().st_size:,} bytes")

    print("\nNext: run scripts/verify_phase1.ps1")
    print("Full dataset validation is still required before Phase 1 is complete.")


if __name__ == "__main__":
    main()