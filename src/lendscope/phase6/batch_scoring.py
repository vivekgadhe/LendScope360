from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import uuid

from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from lendscope.phase5.modeling import (
    map_target,
    prepare_feature_frame,
    probability_logit,
)


# ============================================================
# LENDSCOPE 360 - PHASE 6
# REUSABLE BATCH CREDIT RISK SCORING
# ============================================================

MODEL_VERSION = "phase5-complete-gradient-boosting-calibrated"

DEFAULT_CHUNK_SIZE = 50_000


# ------------------------------------------------------------
# 1. PATHS AND MODEL METADATA
# ------------------------------------------------------------

def sha256_file(path: Path) -> str:

    digest = hashlib.sha256()

    with path.open("rb") as handle:
        for chunk in iter(
            lambda: handle.read(1024 * 1024),
            b"",
        ):
            digest.update(chunk)

    return digest.hexdigest()


def load_scoring_context(
    root: Path,
) -> dict[str, Any]:

    model_path = (
        root / "models" / "phase5"
        / "champion_calibrated.joblib"
    )

    discovery_path = (
        root / "data" / "analytics" / "phase5"
        / "phase5_data_discovery.json"
    )

    verification_path = (
        root / "reports" / "phase5"
        / "phase5_verification.json"
    )

    for path in (
        model_path,
        discovery_path,
        verification_path,
    ):
        if not path.is_file():
            raise FileNotFoundError(path)

    bundle = joblib.load(model_path)

    verification = json.loads(
        verification_path.read_text(encoding="utf-8")
    )

    if verification["status"] != "passed":
        raise RuntimeError(
            "Phase 5 verification is not marked passed."
        )

    required = [
        "preprocessor",
        "estimator",
        "calibrator",
        "numeric_features",
        "categorical_features",
        "feature_columns",
        "model_family",
        "decision_threshold",
    ]

    missing = [
        key for key in required
        if key not in bundle
    ]

    if missing:
        raise RuntimeError(
            f"Incomplete champion model: {missing}"
        )

    if bundle["calibrator"] is None:
        raise RuntimeError(
            "Champion probability calibrator is missing."
        )

    discovery = json.loads(
        discovery_path.read_text(encoding="utf-8")
    )

    dataset = Path(discovery["dataset_path"])

    if not dataset.is_absolute():
        dataset = root / dataset

    if not dataset.is_file():
        raise FileNotFoundError(dataset)

    feature_columns = bundle["feature_columns"]

    missing_features = [
        field
        for field in feature_columns
        if field not in discovery["columns"]
    ]

    if missing_features:
        raise RuntimeError(
            f"Model features missing from source: {missing_features}"
        )

    model_hash = sha256_file(model_path)

    scoring_metadata = {
        "scoring_run_id": str(uuid.uuid4()),
        "scored_at_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "model_version": MODEL_VERSION,
        "model_family": bundle["model_family"],
        "model_artifact": str(
            model_path.relative_to(root)
        ).replace("\\", "/"),
        "model_artifact_sha256": model_hash,
        "model_decision_threshold": float(
            bundle["decision_threshold"]
        ),
        "target_definition": (
            "Fully Paid=0; Charged Off/Default=1; "
            "unresolved outcomes remain unlabelled."
        ),
        "probability_interpretation": (
            "Historical resolved-loan outcome probability estimate; "
            "not fixed-horizon regulatory PD."
        ),
    }

    return {
        "bundle": bundle,
        "dataset": dataset,
        "discovery": discovery,
        "metadata": scoring_metadata,
    }


# ------------------------------------------------------------
# 2. SCORE ONE DATAFRAME CHUNK
# ------------------------------------------------------------

PORTFOLIO_COLUMNS = [
    "id",
    "issue_d",
    "grade",
    "purpose",
    "addr_state",
    "loan_amnt",
    "funded_amnt",
    "loan_status",
]


def score_chunk(
    frame: pd.DataFrame,
    bundle: dict[str, Any],
    metadata: dict[str, Any],
) -> pd.DataFrame:

    if frame.empty:
        return pd.DataFrame()

    feature_columns = bundle["feature_columns"]

    missing_features = [
        column
        for column in feature_columns
        if column not in frame.columns
    ]

    if missing_features:
        raise RuntimeError(
            f"Required scoring fields missing: {missing_features}"
        )

    X = prepare_feature_frame(
        frame,
        bundle["numeric_features"],
        bundle["categorical_features"],
    )

    transformed = bundle["preprocessor"].transform(X)

    raw_probabilities = bundle["estimator"].predict_proba(
        transformed
    )[:, 1]

    calibrated_probabilities = bundle["calibrator"].predict_proba(
        probability_logit(raw_probabilities)
    )[:, 1]

    probabilities = np.asarray(
        calibrated_probabilities,
        dtype=np.float64,
    )

    if not np.isfinite(probabilities).all():
        raise RuntimeError(
            "Non-finite probabilities encountered during scoring."
        )

    if (
        (probabilities < 0).any()
        or (probabilities > 1).any()
    ):
        raise RuntimeError(
            "Predicted probabilities outside [0, 1]."
        )

    threshold = metadata["model_decision_threshold"]

    actual_status = (
        frame["loan_status"]
        .astype("string")
        .str.strip()
    )

    observed_target = map_target(actual_status)

    # Metadata and actual outcomes are retained separately
    # from model predictors.
    output = pd.DataFrame(index=frame.index)

    output["loan_id"] = (
        frame["id"].astype("string")
        if "id" in frame.columns
        else pd.Series(pd.NA, index=frame.index, dtype="string")
    )

    for column in [
        "issue_d",
        "grade",
        "purpose",
        "addr_state",
    ]:
        output[column] = (
            frame[column].astype("string")
            if column in frame.columns
            else pd.NA
        )

    for column in [
        "loan_amnt",
        "funded_amnt",
    ]:
        output[column] = (
            pd.to_numeric(
                frame[column],
                errors="coerce",
            )
            if column in frame.columns
            else np.nan
        )

    output["actual_loan_status"] = actual_status

    output["observed_default_outcome"] = (
        observed_target.astype("Float64")
    )

    output["outcome_resolved"] = (
        observed_target.notna()
    )

    output["predicted_default_probability"] = probabilities

    output["predicted_non_default_probability"] = (
        1.0 - probabilities
    )

    output["predicted_default_at_model_threshold"] = (
        probabilities >= threshold
    )

    # Risk category is intentionally deferred to Phase 6 Step 3.
    output["model_decision_threshold"] = threshold

    for field, value in metadata.items():
        output[field] = value

    return output.reset_index(drop=True)


# ------------------------------------------------------------
# 3. STREAMING BATCH SCORING
# ------------------------------------------------------------

def run_batch_scoring(
    root: Path,
    chunksize: int = DEFAULT_CHUNK_SIZE,
) -> dict[str, Any]:

    root = Path(root).resolve()

    if chunksize <= 0:
        raise ValueError("chunksize must be positive.")

    print("\n[1/5] Loading champion model and metadata...")

    context = load_scoring_context(root)

    bundle = context["bundle"]
    dataset = context["dataset"]
    discovery = context["discovery"]
    metadata = context["metadata"]

    feature_columns = bundle["feature_columns"]

    print("Model:", metadata["model_family"])
    print("Version:", metadata["model_version"])
    print("Predictors:", len(feature_columns))
    print("SHA-256:", metadata["model_artifact_sha256"])

    output_dir = root / "data" / "processed" / "phase6"
    report_dir = root / "reports" / "phase6"

    output_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)

    output_path = (
        output_dir / "loan_level_risk_scores.csv.gz"
    )

    temporary_path = output_path.with_name(
        f".{output_path.name}.{uuid.uuid4().hex}.tmp"
    )

    print("\n[2/5] Preparing chunked dataset scan...")

    input_columns = list(dict.fromkeys(
        feature_columns + PORTFOLIO_COLUMNS
    ))

    source_columns = set(discovery["columns"])

    missing_input = sorted(
        set(input_columns) - source_columns
    )

    if missing_input:
        raise RuntimeError(
            f"Scoring source is missing required columns: {missing_input}"
        )

    total_rows = 0
    resolved_rows = 0
    unresolved_rows = 0
    positive_observed = 0
    negative_observed = 0

    predicted_positive = 0

    probability_sum = 0.0
    probability_min = 1.0
    probability_max = 0.0

    status_counts: Counter[str] = Counter()

    print("\n[3/5] Scoring all source records...")

    try:

        with gzip.open(
            temporary_path,
            mode="wt",
            encoding="utf-8",
            newline="",
            compresslevel=5,
        ) as output_handle:

            for chunk in pd.read_csv(
                dataset,
                compression="infer",
                usecols=input_columns,
                chunksize=chunksize,
                low_memory=False,
            ):

                scored = score_chunk(
                    chunk,
                    bundle,
                    metadata,
                )

                scored.to_csv(
                    output_handle,
                    index=False,
                    header=(total_rows == 0),
                )

                chunk_rows = len(scored)

                total_rows += chunk_rows

                observed = scored[
                    "observed_default_outcome"
                ]

                resolved_mask = observed.notna()

                resolved_chunk = int(
                    resolved_mask.sum()
                )

                unresolved_chunk = (
                    chunk_rows - resolved_chunk
                )

                resolved_rows += resolved_chunk
                unresolved_rows += unresolved_chunk

                positive_observed += int(
                    observed.eq(1).sum()
                )

                negative_observed += int(
                    observed.eq(0).sum()
                )

                predicted_positive += int(
                    scored[
                        "predicted_default_at_model_threshold"
                    ].sum()
                )

                probabilities = scored[
                    "predicted_default_probability"
                ].to_numpy(dtype=float)

                probability_sum += float(
                    probabilities.sum()
                )

                probability_min = min(
                    probability_min,
                    float(probabilities.min()),
                )

                probability_max = max(
                    probability_max,
                    float(probabilities.max()),
                )

                statuses = (
                    scored["actual_loan_status"]
                    .fillna("(Missing)")
                    .astype(str)
                )

                status_counts.update(
                    statuses.value_counts().to_dict()
                )

                if total_rows % (chunksize * 2) == 0:
                    print(
                        f"Scored {total_rows:,} records...",
                        flush=True,
                    )

        if total_rows == 0:
            raise RuntimeError("No source records were scored.")

        if total_rows != int(discovery["dataset_rows_scanned"]):
            raise RuntimeError(
                f"Scoring row reconciliation failed: "
                f"{total_rows:,} != "
                f"{discovery['dataset_rows_scanned']:,}"
            )

        if resolved_rows + unresolved_rows != total_rows:
            raise RuntimeError(
                "Resolved/unresolved row reconciliation failed."
            )

        # Atomic replacement after complete successful scoring.
        os.replace(
            temporary_path,
            output_path,
        )

    finally:
        temporary_path.unlink(missing_ok=True)

    print("\n[4/5] Writing scoring metadata...")

    summary = {
        "phase": 6,
        "status": "batch_scoring_completed",
        **metadata,
        "dataset": str(dataset.relative_to(root)).replace("\\", "/"),
        "output_file": str(
            output_path.relative_to(root)
        ).replace("\\", "/"),
        "rows_expected": int(
            discovery["dataset_rows_scanned"]
        ),
        "rows_scored": total_rows,
        "row_count_reconciled": (
            total_rows == int(discovery["dataset_rows_scanned"])
        ),
        "resolved_rows": resolved_rows,
        "unresolved_rows": unresolved_rows,
        "observed_default_rows": positive_observed,
        "observed_non_default_rows": negative_observed,
        "predicted_default_at_model_threshold_rows": predicted_positive,
        "mean_predicted_default_probability": (
            probability_sum / total_rows
        ),
        "minimum_predicted_default_probability": probability_min,
        "maximum_predicted_default_probability": probability_max,
        "loan_status_counts": dict(status_counts),
        "chunk_size": chunksize,
        "predictor_count": len(feature_columns),
        "risk_bands_assigned": False,
        "risk_band_status": (
            "Pending validation-derived risk thresholds in Phase 6 Step 3."
        ),
        "source_dataset_modified": False,
    }

    summary_path = report_dir / "phase6_scoring_summary.json"

    summary_path.write_text(
        json.dumps(
            summary,
            indent=2,
            default=str,
            allow_nan=False,
        ),
        encoding="utf-8",
    )

    print("\n[5/5] Batch scoring completed.")

    print("Rows scored:", f"{total_rows:,}")
    print("Resolved:", f"{resolved_rows:,}")
    print("Unresolved:", f"{unresolved_rows:,}")
    print(
        "Mean predicted probability:",
        f"{summary['mean_predicted_default_probability']:.4%}",
    )

    print("Output:", output_path)
    print("Summary:", summary_path)

    return summary


# ------------------------------------------------------------
# 4. COMMAND LINE INTERFACE
# ------------------------------------------------------------

def main() -> None:

    parser = argparse.ArgumentParser(
        description="LendScope 360 Phase 6 batch risk scoring."
    )

    parser.add_argument(
        "--root",
        type=Path,
        default=Path.cwd(),
    )

    parser.add_argument(
        "--chunksize",
        type=int,
        default=DEFAULT_CHUNK_SIZE,
    )

    args = parser.parse_args()

    result = run_batch_scoring(
        args.root,
        args.chunksize,
    )

    print("\nFinal scoring summary:")
    print(
        json.dumps(
            result,
            indent=2,
            default=str,
        )
    )


if __name__ == "__main__":
    main()
