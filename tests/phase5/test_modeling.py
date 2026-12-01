import pandas as pd

from lendscope.phase5.modeling import (
    create_time_boundaries,
    map_target,
    select_model_features,
    split_name_for_period,
)


def test_target_mapping():
    statuses = pd.Series([
        "Fully Paid",
        "Charged Off",
        "Default",
        "Does not meet the credit policy. Status:Fully Paid",
        "Does not meet the credit policy. Status:Charged Off",
        "Current",
        "Late (31-120 days)",
    ])

    result = map_target(statuses).tolist()

    assert result[:5] == [0, 1, 1, 0, 1]
    assert pd.isna(result[5])
    assert pd.isna(result[6])


def test_unresolved_statuses_are_not_labelled():
    statuses = pd.Series([
        "Current",
        "In Grace Period",
        "Late (16-30 days)",
        "Late (31-120 days)",
    ])

    assert map_target(statuses).isna().all()


def test_chronological_boundaries():
    boundaries = create_time_boundaries(
        "2007-06-01",
        "2018-12-01",
    )

    assert boundaries["first_month"] < boundaries["train_end"]
    assert boundaries["train_end"] < boundaries["validation_end"]
    assert boundaries["validation_end"] < boundaries["last_month"]


def test_split_assignment_is_chronological():
    boundaries = create_time_boundaries(
        "2007-06-01",
        "2018-12-01",
    )

    assert (
        split_name_for_period(
            boundaries["first_month"],
            boundaries,
        )
        == "train"
    )

    assert (
        split_name_for_period(
            boundaries["train_end"] + 1,
            boundaries,
        )
        == "validation"
    )

    assert (
        split_name_for_period(
            boundaries["validation_end"] + 1,
            boundaries,
        )
        == "test"
    )


def test_feature_whitelist_excludes_leakage_and_geography():
    columns = [
        "loan_status",
        "issue_d",
        "id",
        "total_pymnt",
        "recoveries",
        "addr_state",
        "p2_fico_midpoint",
        "p2_term_months",
        "p2_grade_risk_ordinal",
        "home_ownership",
        "purpose",
    ]

    discovery = {
        "application_feature_candidates": [
            "p2_term_months",
            "home_ownership",
            "addr_state",
        ],
        "issuance_feature_candidates": [
            "p2_grade_risk_ordinal",
        ],
    }

    numeric, categorical, excluded = select_model_features(
        columns,
        discovery,
    )

    selected = numeric + categorical

    assert "p2_term_months" in selected
    assert "p2_grade_risk_ordinal" in selected
    assert "home_ownership" in selected

    assert "loan_status" not in selected
    assert "issue_d" not in selected
    assert "id" not in selected
    assert "total_pymnt" not in selected
    assert "recoveries" not in selected
    assert "addr_state" not in selected
    assert "p2_fico_midpoint" not in selected

    assert any(
        item["feature"] == "addr_state"
        for item in excluded
    )


def test_target_mapping_is_case_and_whitespace_tolerant():
    statuses = pd.Series([
        " fully paid ",
        "CHARGED OFF",
        " default ",
    ])

    assert map_target(statuses).tolist() == [0, 1, 1]
