import numpy as np
import pandas as pd

from lendscope.phase6.batch_scoring import score_chunk


class FakePreprocessor:

    def transform(self, frame):
        return np.zeros((len(frame), 1))


class FakeEstimator:

    def predict_proba(self, matrix):
        return np.tile(
            np.array([[0.7, 0.3]]),
            (len(matrix), 1),
        )


class FakeCalibrator:

    def predict_proba(self, matrix):
        return np.tile(
            np.array([[0.8, 0.2]]),
            (len(matrix), 1),
        )


def fake_bundle():

    return {
        "preprocessor": FakePreprocessor(),
        "estimator": FakeEstimator(),
        "calibrator": FakeCalibrator(),
        "numeric_features": [],
        "categorical_features": [],
        "feature_columns": [],
        "model_family": "Gradient Boosting",
        "decision_threshold": 0.25,
    }


def fake_metadata():

    return {
        "scoring_run_id": "test-run",
        "scored_at_utc": "2026-12-02T00:00:00+00:00",
        "model_version": "test-model-version",
        "model_family": "Gradient Boosting",
        "model_artifact": "models/phase5/test.joblib",
        "model_artifact_sha256": "abc123",
        "model_decision_threshold": 0.25,
        "target_definition": "Test target definition",
        "probability_interpretation": "Test probability interpretation",
    }


def test_score_chunk_produces_probability_and_metadata():

    frame = pd.DataFrame({
        "id": ["1001", "1002"],
        "issue_d": ["Jan-2018", "Feb-2018"],
        "grade": ["B", "C"],
        "purpose": ["debt_consolidation", "credit_card"],
        "addr_state": ["CA", "NY"],
        "loan_amnt": [10000, 15000],
        "funded_amnt": [10000, 15000],
        "loan_status": ["Fully Paid", "Current"],
    })

    output = score_chunk(
        frame,
        fake_bundle(),
        fake_metadata(),
    )

    assert len(output) == 2

    assert output["predicted_default_probability"].tolist() == [
        0.2,
        0.2,
    ]

    assert output["predicted_non_default_probability"].tolist() == [
        0.8,
        0.8,
    ]

    assert output["loan_id"].tolist() == ["1001", "1002"]

    assert output["model_version"].eq(
        "test-model-version"
    ).all()


def test_unresolved_outcomes_remain_unlabelled():

    frame = pd.DataFrame({
        "id": ["1", "2", "3"],
        "loan_status": [
            "Fully Paid",
            "Charged Off",
            "Current",
        ],
    })

    output = score_chunk(
        frame,
        fake_bundle(),
        fake_metadata(),
    )

    assert output["observed_default_outcome"].iloc[0] == 0
    assert output["observed_default_outcome"].iloc[1] == 1

    assert pd.isna(
        output["observed_default_outcome"].iloc[2]
    )

    assert output["outcome_resolved"].tolist() == [
        True,
        True,
        False,
    ]


def test_batch_scoring_does_not_assign_risk_bands():

    frame = pd.DataFrame({
        "id": ["1001"],
        "loan_status": ["Current"],
    })

    output = score_chunk(
        frame,
        fake_bundle(),
        fake_metadata(),
    )

    assert "predicted_default_probability" in output.columns
    assert "model_version" in output.columns
    assert "risk_band" not in output.columns


def test_actual_outcome_is_separate_from_predictions():

    frame = pd.DataFrame({
        "id": ["1001", "1002"],
        "loan_status": ["Fully Paid", "Charged Off"],
    })

    output = score_chunk(
        frame,
        fake_bundle(),
        fake_metadata(),
    )

    assert output["observed_default_outcome"].tolist() == [
        0.0,
        1.0,
    ]

    assert output["predicted_default_probability"].tolist() == [
        0.2,
        0.2,
    ]
