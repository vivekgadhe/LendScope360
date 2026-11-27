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
