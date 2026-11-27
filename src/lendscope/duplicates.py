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
