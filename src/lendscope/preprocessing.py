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
