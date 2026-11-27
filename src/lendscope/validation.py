from collections import Counter

import pandas as pd


def validate_chunk(frame: pd.DataFrame) -> Counter:
    results = Counter()

    numeric_columns = [
        "loan_amnt",
        "funded_amnt",
        "int_rate",
        "annual_inc",
        "dti",
        "revol_util",
        "fico_range_low",
        "fico_range_high",
    ]

    numeric = {}

    for column in numeric_columns:
        if column in frame.columns:
            numeric[column] = pd.to_numeric(
                frame[column],
                errors="coerce",
            )

    rules = {
        "loan_amnt_nonpositive": (
            "loan_amnt",
            lambda x: x <= 0,
        ),
        "funded_amnt_nonpositive": (
            "funded_amnt",
            lambda x: x <= 0,
        ),
        "interest_rate_outside_0_100": (
            "int_rate",
            lambda x: (x < 0) | (x > 100),
        ),
        "annual_income_negative": (
            "annual_inc",
            lambda x: x < 0,
        ),
        "dti_outside_0_100": (
            "dti",
            lambda x: (x < 0) | (x > 100),
        ),
        "revol_util_outside_0_100": (
            "revol_util",
            lambda x: (x < 0) | (x > 100),
        ),
        "fico_low_outside_300_850": (
            "fico_range_low",
            lambda x: (x < 300) | (x > 850),
        ),
        "fico_high_outside_300_850": (
            "fico_range_high",
            lambda x: (x < 300) | (x > 850),
        ),
    }

    for rule, (column, predicate) in rules.items():
        if column in numeric:
            results[rule] += int(
                predicate(numeric[column]).fillna(False).sum()
            )

    low = numeric.get("fico_range_low")
    high = numeric.get("fico_range_high")

    if low is not None and high is not None:
        results["fico_range_inverted"] += int(
            (low > high).fillna(False).sum()
        )

    if "id" in frame.columns:
        results["loan_id_missing"] += int(
            frame["id"].isna().sum()
        )

    return results


DESCRIPTIONS = {
    "loan_amnt_nonpositive": "Loan amount must be positive.",
    "funded_amnt_nonpositive": "Funded amount must be positive.",
    "interest_rate_outside_0_100": "Interest rate outside broad bounds.",
    "annual_income_negative": "Negative annual income.",
    "dti_outside_0_100": "DTI requires source-aware review.",
    "revol_util_outside_0_100": "Revolving utilization requires review.",
    "fico_low_outside_300_850": "FICO lower bound outside broad limits.",
    "fico_high_outside_300_850": "FICO upper bound outside broad limits.",
    "fico_range_inverted": "Lower FICO bound exceeds upper bound.",
    "loan_id_missing": "Loan identifier missing.",
}
