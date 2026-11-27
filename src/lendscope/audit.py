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
