import numpy as np
import pandas as pd

from lendscope.phase6.portfolio_intelligence import (
    assign_risk_band,
    cohort_labels,
    derive_risk_thresholds,
    wilson_interval,
)


def test_assign_risk_band_boundaries():

    result = assign_risk_band(
        np.array([0.05, 0.10, 0.15, 0.20, 0.30]),
        0.10,
        0.20,
    )

    assert result.tolist() == [
        "Low",
        "Low",
        "Medium",
        "Medium",
        "High",
    ]


def test_thresholds_derived_from_monotonic_validation_data():

    rng = np.random.default_rng(42)

    low = rng.uniform(0.01, 0.10, 4000)
    medium = rng.uniform(0.11, 0.25, 4000)
    high = rng.uniform(0.26, 0.60, 4000)

    probabilities = np.concatenate([
        low,
        medium,
        high,
    ])

    outcomes = np.concatenate([
        rng.binomial(1, 0.05, len(low)),
        rng.binomial(1, 0.20, len(medium)),
        rng.binomial(1, 0.55, len(high)),
    ])

    result = derive_risk_thresholds(
        probabilities,
        outcomes,
    )

    assert result["lower_threshold"] < result["upper_threshold"]

    rates = result["validation_observed_default_rates"]

    assert rates[0] < rates[1] < rates[2]

    assert result["validation_ordering_passed"] is True
    assert result["test_data_used_for_threshold_selection"] is False


def test_threshold_method_rejects_unseparated_default_rates():

    probabilities = np.linspace(0.01, 0.99, 1000)

    # Deliberately non-monotonic outcomes.
    outcomes = np.tile(
        np.array([0, 1]),
        500,
    )

    try:
        result = derive_risk_thresholds(
            probabilities,
            outcomes,
        )
    except RuntimeError:
        return

    assert result["validation_observed_default_rates"][0] < (
        result["validation_observed_default_rates"][1]
    ) < result["validation_observed_default_rates"][2]


def test_cohort_assignment():

    dates = pd.Series([
        "Jan-2008",
        "Jan-2015",
        "Jan-2018",
        None,
    ])

    boundaries = {
        "train_end": "2014-12",
        "validation_end": "2016-12",
    }

    result = cohort_labels(
        dates,
        boundaries,
    )

    assert result.tolist() == [
        "train",
        "validation",
        "test",
        "unknown_date",
    ]


def test_wilson_interval():

    lower, upper = wilson_interval(
        successes=20,
        total=100,
    )

    assert 0 <= lower < 0.20 < upper <= 1


def test_wilson_interval_empty_group():

    lower, upper = wilson_interval(
        successes=0,
        total=0,
    )

    assert lower is None
    assert upper is None
