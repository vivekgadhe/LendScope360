from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

SRC = ROOT / "src"

if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from lendscope.phase5.modeling import (
    prepare_feature_frame,
    probability_logit,
)

MODEL_PATH = ROOT / "models/phase5/champion_calibrated.joblib"

DISCOVERY_PATH = (
    ROOT / "data/analytics/phase5/phase5_data_discovery.json"
)

REPORT_PATH = (
    ROOT / "reports/phase5/phase5_summary.json"
)


def main() -> None:

    for path in (
        MODEL_PATH,
        DISCOVERY_PATH,
        REPORT_PATH,
    ):
        if not path.is_file():
            raise FileNotFoundError(path)

    print("\n[1/5] Loading Phase 5 champion...")

    bundle = joblib.load(MODEL_PATH)

    required_keys = [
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
        key for key in required_keys
        if key not in bundle
    ]

    if missing:
        raise RuntimeError(
            f"Champion artifact missing keys: {missing}"
        )

    if bundle["model_family"] != "Gradient Boosting":
        raise RuntimeError(
            "Unexpected champion model family."
        )

    if bundle["calibrator"] is None:
        raise RuntimeError(
            "Champion probability calibrator is missing."
        )

    print("Champion:", bundle["model_family"])
    print("Features:", len(bundle["feature_columns"]))

    print("\n[2/5] Checking Phase 5 model metadata...")

    phase5_summary = json.loads(
        REPORT_PATH.read_text(encoding="utf-8")
    )

    if phase5_summary["status"] != "completed":
        raise RuntimeError("Phase 5 is not marked completed.")

    print("Phase 5 status:", phase5_summary["status"])
    print("Phase 5 champion:", phase5_summary["champion_family"])

    print("\n[3/5] Locating Phase 2 dataset...")

    discovery = json.loads(
        DISCOVERY_PATH.read_text(encoding="utf-8")
    )

    dataset = Path(discovery["dataset_path"])

    if not dataset.is_absolute():
        dataset = ROOT / dataset

    if not dataset.is_file():
        raise FileNotFoundError(dataset)

    print("Dataset:", dataset)
    print("Rows:", f"{discovery['dataset_rows_scanned']:,}")

    print("\n[4/5] Scoring a sample of actual records...")

    features = bundle["feature_columns"]

    missing_features = [
        column for column in features
        if column not in discovery["columns"]
    ]

    if missing_features:
        raise RuntimeError(
            f"Model features missing from source: {missing_features}"
        )

    sample = pd.read_csv(
        dataset,
        compression="infer",
        usecols=features,
        nrows=100,
        low_memory=False,
    )

    if len(sample) != 100:
        raise RuntimeError(
            f"Expected 100 scoring records, received {len(sample)}."
        )

    X = prepare_feature_frame(
        sample,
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

    if not np.isfinite(calibrated_probabilities).all():
        raise RuntimeError("Model produced non-finite probabilities.")

    if (
        (calibrated_probabilities < 0).any()
        or (calibrated_probabilities > 1).any()
    ):
        raise RuntimeError("Model produced probabilities outside [0, 1].")

    print("Records scored:", len(sample))
    print(
        "Probability range:",
        round(float(calibrated_probabilities.min()), 6),
        "to",
        round(float(calibrated_probabilities.max()), 6),
    )

    print(
        "Mean historical default-outcome probability:",
        round(float(calibrated_probabilities.mean()), 6),
    )

    print("\n[5/5] Checking Phase 4 SQL environment...")

    env_file = ROOT / ".env.phase4"

    print("Phase 4 environment file exists:", env_file.is_file())

    import subprocess

    check = subprocess.run(
        [
            "docker",
            "inspect",
            "--format",
            "{{.State.Status}}",
            "lendscope360-phase4-db",
        ],
        capture_output=True,
        text=True,
        check=False,
    )

    if check.returncode == 0:
        print("Phase 4 database container:", check.stdout.strip())
    else:
        print("Phase 4 database container not currently available.")

    result = {
        "phase": 6,
        "status": "preflight_passed",
        "champion_model": bundle["model_family"],
        "phase5_baseline_tag": "phase-5-complete",
        "dataset": str(dataset.relative_to(ROOT)),
        "dataset_rows": discovery["dataset_rows_scanned"],
        "predictor_count": len(features),
        "sample_records_scored": len(sample),
        "probability_min": float(calibrated_probabilities.min()),
        "probability_max": float(calibrated_probabilities.max()),
        "mean_probability": float(calibrated_probabilities.mean()),
        "risk_probability_interpretation": (
            "Historical resolved-loan outcome probability estimate; "
            "not fixed-horizon regulatory PD."
        ),
    }

    destination = ROOT / "reports/phase6/phase6_preflight.json"

    destination.write_text(
        json.dumps(result, indent=2),
        encoding="utf-8",
    )

    print("\nPreflight report:", destination)
    print(json.dumps(result, indent=2))

    print("\nPHASE 6 PREFLIGHT PASSED")


if __name__ == "__main__":
    main()
