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
