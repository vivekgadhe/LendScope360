from pathlib import Path
import json
import pandas as pd
from lendscope.io import iter_csv_chunks

DATE_COLUMNS = {"issue_d", "earliest_cr_line", "last_pymnt_d", "next_pymnt_d", "last_credit_pull_d"}

def clean_chunk(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    result.columns = [str(c).strip().lower().replace(" ", "_").replace("-", "_") for c in result.columns]
    for c in result.select_dtypes(include=["object", "string"]).columns:
        result[c] = result[c].astype("string").str.strip().replace({"": pd.NA, "nan": pd.NA, "None": pd.NA})
    for c in DATE_COLUMNS.intersection(result.columns):
        result[c] = pd.to_datetime(result[c], format="%b-%Y", errors="coerce")
    return result

def run_preprocessing(input_path: Path, output_path: Path, chunksize: int = 100_000) -> dict:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.unlink(missing_ok=True)
    count, first = 0, True
    for chunk in iter_csv_chunks(input_path, chunksize):
        clean = clean_chunk(chunk)
        clean.to_csv(output_path, mode="w" if first else "a", header=first, index=False, date_format="%Y-%m-%d")
        count += len(clean)
        first = False
    result = {"source_file": Path(input_path).name, "output_file": output_path.name,
              "rows_written": count, "chunksize": chunksize,
              "transformations": ["normalized column names", "trimmed text values",
              "converted empty text placeholders to missing", "parsed selected Lending Club dates",
              "did not drop rows/columns, impute missing values, or remove outliers"]}
    output_path.with_suffix(output_path.suffix + ".summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result
