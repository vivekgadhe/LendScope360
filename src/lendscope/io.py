from pathlib import Path
import pandas as pd

def validate_input_path(path: Path) -> Path:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Input file not found: {path}")
    if path.suffix.lower() not in {".csv", ".gz"}:
        raise ValueError("Expected .csv or .csv.gz input")
    return path

def iter_csv_chunks(path: Path, chunksize: int = 100_000):
    path = validate_input_path(path)
    if chunksize < 1:
        raise ValueError("chunksize must be positive")
    yield from pd.read_csv(path, compression="infer", chunksize=chunksize, low_memory=False)
