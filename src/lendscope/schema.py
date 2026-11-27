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
