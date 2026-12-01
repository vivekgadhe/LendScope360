from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    GradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.utils.class_weight import compute_sample_weight


# ============================================================
# LENDSCOPE 360 - PHASE 5
# CREDIT RISK PREDICTION & MACHINE LEARNING
# ============================================================

RANDOM_STATE = 42

DEFAULT_TRAIN_CAP = 60_000
DEFAULT_VALIDATION_CAP = 20_000
DEFAULT_TEST_CAP = 20_000
DEFAULT_CHUNK_SIZE = 150_000


# ------------------------------------------------------------
# 1. TARGET DEFINITION
# ------------------------------------------------------------

TARGET_MAP = {
    "fully paid": 0,
    "charged off": 1,
    "default": 1,
    "does not meet the credit policy. status:fully paid": 0,
    "does not meet the credit policy. status:charged off": 1,
}


def map_target(statuses: pd.Series) -> pd.Series:
    """Map terminal loan statuses to binary outcomes.

    Unresolved and unrecognized statuses remain missing.
    """
    normalized = (
        statuses.astype("string")
        .str.strip()
        .str.lower()
    )

    return normalized.map(TARGET_MAP)


# ------------------------------------------------------------
# 2. APPROVED PREDICTOR WHITELIST
# ------------------------------------------------------------

APPLICATION_NUMERIC = [
    "p2_term_months",
    "p2_emp_length_years_est",
    "p2_loan_amnt_validated",
    "p2_annual_inc_validated",
    "p2_dti_validated_pct",
    "p2_revol_util_validated_pct",
    "p2_is_joint_application",
    "p2_household_annual_income_validated",
    "p2_household_dti_validated_pct",
    "p2_loan_to_household_income_ratio",
    "p2_log_loan_amnt",
    "p2_log_annual_inc",
    "p2_revolving_balance_to_income_ratio",
    "p2_open_to_total_account_ratio",
    "p2_has_recent_2yr_delinquency",
    "p2_has_public_record",
    "delinq_2yrs",
    "inq_last_6mths",
    "mths_since_last_delinq",
    "mths_since_last_record",
    "open_acc",
    "pub_rec",
    "revol_bal",
    "total_acc",
]

ISSUANCE_NUMERIC = [
    "p2_grade_risk_ordinal",
    "p2_subgrade_risk_ordinal",
    "p2_credit_history_months_at_issue",
    "p2_funded_amnt_validated",
    "p2_int_rate_validated_pct",
    "p2_installment_to_household_monthly_income_ratio",
    "p2_funded_to_requested_ratio",
]

APPLICATION_CATEGORICAL = [
    "home_ownership",
    "verification_status",
    "purpose",
]

ISSUANCE_CATEGORICAL = [
    "initial_list_status",
    "disbursement_method",
]

NUMERIC_FEATURES = APPLICATION_NUMERIC + ISSUANCE_NUMERIC

CATEGORICAL_FEATURES = (
    APPLICATION_CATEGORICAL + ISSUANCE_CATEGORICAL
)

# Geographic field excluded from the baseline model.
POLICY_EXCLUDED_FIELDS = {
    "addr_state": (
        "Geographic proxy risk; excluded from the initial baseline model."
    ),
}

# FICO engineered fields are intentionally excluded.
LINEAGE_PENDING_FIELDS = [
    "p2_fico_midpoint",
    "p2_fico_range_width",
]


def select_model_features(
    columns: list[str],
    discovery: dict[str, Any],
) -> tuple[list[str], list[str], list[dict[str, str]]]:
    """Select features only from the approved Phase 2 candidate lists."""

    available = set(columns)

    discovered_candidates = set(
        discovery.get("application_feature_candidates", [])
    ) | set(
        discovery.get("issuance_feature_candidates", [])
    )

    numeric = [
        feature
        for feature in NUMERIC_FEATURES
        if feature in available and feature in discovered_candidates
    ]

    categorical = [
        feature
        for feature in CATEGORICAL_FEATURES
        if feature in available and feature in discovered_candidates
    ]

    excluded = []

    for field, reason in POLICY_EXCLUDED_FIELDS.items():
        if field in available:
            excluded.append({
                "feature": field,
                "decision": "EXCLUDED",
                "reason": reason,
            })

    for field in LINEAGE_PENDING_FIELDS:
        if field in available:
            excluded.append({
                "feature": field,
                "decision": "EXCLUDED",
                "reason": (
                    "Phase 2 engineered FICO lineage requires reconciliation."
                ),
            })

    if not numeric and not categorical:
        raise RuntimeError(
            "No approved predictor columns were found in the Phase 2 dataset."
        )

    return numeric, categorical, excluded


# ------------------------------------------------------------
# 3. CHRONOLOGICAL DATA SPLITTING
# ------------------------------------------------------------

def create_time_boundaries(
    start_date: str | pd.Timestamp,
    end_date: str | pd.Timestamp,
) -> dict[str, pd.Period]:
    """Create chronological 70/15/15 issue-month boundaries."""

    start = pd.Period(pd.Timestamp(start_date), freq="M")
    end = pd.Period(pd.Timestamp(end_date), freq="M")

    months = pd.period_range(start=start, end=end, freq="M")

    if len(months) < 12:
        raise ValueError(
            "Insufficient date coverage for chronological modelling."
        )

    train_count = int(np.floor(len(months) * 0.70))
    validation_count = int(np.floor(len(months) * 0.15))

    train_count = max(train_count, 1)
    validation_count = max(validation_count, 1)

    if train_count + validation_count >= len(months):
        raise ValueError("Invalid chronological split boundaries.")

    return {
        "train_end": months[train_count - 1],
        "validation_end": months[
            train_count + validation_count - 1
        ],
        "first_month": months[0],
        "last_month": months[-1],
    }


def split_name_for_period(
    period: pd.Period,
    boundaries: dict[str, pd.Period],
) -> str | None:

    if pd.isna(period):
        return None

    if period <= boundaries["train_end"]:
        return "train"

    if period <= boundaries["validation_end"]:
        return "validation"

    return "test"


def parse_issue_dates(values: pd.Series) -> pd.Series:
    """Parse the Phase 2 issue-date formats."""

    text = values.astype("string").str.strip()

    parsed = pd.to_datetime(
        text,
        format="%b-%Y",
        errors="coerce",
    )

    remaining = parsed.isna() & text.notna()

    if remaining.any():
        parsed.loc[remaining] = pd.to_datetime(
            text.loc[remaining],
            format="%Y-%m-%d",
            errors="coerce",
        )

    remaining = parsed.isna() & text.notna()

    if remaining.any():
        parsed.loc[remaining] = pd.to_datetime(
            text.loc[remaining],
            format="mixed",
            errors="coerce",
        )

    return parsed


# ------------------------------------------------------------
# 4. FEATURE PREPROCESSING
# ------------------------------------------------------------

def prepare_feature_frame(
    frame: pd.DataFrame,
    numeric_features: list[str],
    categorical_features: list[str],
) -> pd.DataFrame:

    result = frame[
        numeric_features + categorical_features
    ].copy()

    for column in numeric_features:
        values = pd.to_numeric(
            result[column],
            errors="coerce",
        )

        result[column] = values.replace(
            [np.inf, -np.inf],
            np.nan,
        )

    for column in categorical_features:
        values = result[column].astype("string").str.strip()
        values = values.mask(values.eq(""), pd.NA)

        result[column] = (
            values.astype(object)
            .where(values.notna(), np.nan)
        )

    return result


def build_preprocessor(
    numeric_features: list[str],
    categorical_features: list[str],
) -> ColumnTransformer:

    transformers = []

    if numeric_features:
        numeric_pipeline = Pipeline([
            (
                "imputer",
                SimpleImputer(
                    strategy="median",
                    add_indicator=True,
                    keep_empty_features=True,
                ),
            ),
            (
                "scaler",
                StandardScaler(),
            ),
        ])

        transformers.append((
            "numeric",
            numeric_pipeline,
            numeric_features,
        ))

    if categorical_features:
        categorical_pipeline = Pipeline([
            (
                "imputer",
                SimpleImputer(
                    strategy="most_frequent",
                    keep_empty_features=True,
                ),
            ),
            (
                "encoder",
                OneHotEncoder(
                    handle_unknown="ignore",
                    min_frequency=25,
                    sparse_output=False,
                    dtype=np.float32,
                ),
            ),
        ])

        transformers.append((
            "categorical",
            categorical_pipeline,
            categorical_features,
        ))

    return ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        sparse_threshold=0.0,
        verbose_feature_names_out=False,
    )


# ------------------------------------------------------------
# 5. MEMORY-BOUNDED DETERMINISTIC SAMPLING
# ------------------------------------------------------------

def sample_reservoir(
    current: pd.DataFrame | None,
    incoming: pd.DataFrame,
    capacity: int,
) -> pd.DataFrame:

    if incoming.empty:
        return current if current is not None else pd.DataFrame()

    if current is None or current.empty:
        combined = incoming
    else:
        combined = pd.concat(
            [current, incoming],
            ignore_index=True,
        )

    if len(combined) > capacity:
        priorities = combined["_priority"].to_numpy()
        keep = np.argpartition(
            priorities,
            capacity - 1,
        )[:capacity]

        combined = combined.iloc[keep]

    return combined.reset_index(drop=True)


def load_chronological_samples(
    dataset_path: Path,
    discovery: dict[str, Any],
    numeric_features: list[str],
    categorical_features: list[str],
    train_cap: int,
    validation_cap: int,
    test_cap: int,
    chunksize: int,
    random_state: int,
) -> tuple[dict[str, pd.DataFrame], dict[str, Any]]:

    feature_columns = numeric_features + categorical_features
    use_columns = feature_columns + ["loan_status", "issue_d"]

    rng = np.random.default_rng(random_state)

    reservoirs: dict[str, pd.DataFrame | None] = {
        "train": None,
        "validation": None,
        "test": None,
    }

    capacities = {
        "train": train_cap,
        "validation": validation_cap,
        "test": test_cap,
    }

    full_counts = Counter()
    split_counts = {
        name: {
            "records": 0,
            "defaults": 0,
            "non_defaults": 0,
            "earliest_month": None,
            "latest_month": None,
        }
        for name in capacities
    }

    rows_scanned = 0
    unresolved_rows = 0
    labelled_rows_without_date = 0

    start_date = discovery["earliest_issue_date"]
    end_date = discovery["latest_issue_date"]

    boundaries = create_time_boundaries(
        start_date,
        end_date,
    )

    print("\nChronological boundaries:")
    print(f"  First month:       {boundaries['first_month']}")
    print(f"  Training ends:     {boundaries['train_end']}")
    print(f"  Validation ends:   {boundaries['validation_end']}")
    print(f"  Test ends:         {boundaries['last_month']}")

    for chunk in pd.read_csv(
        dataset_path,
        compression="infer",
        usecols=use_columns,
        chunksize=chunksize,
        low_memory=False,
    ):

        rows_scanned += len(chunk)

        statuses = (
            chunk["loan_status"]
            .astype("string")
            .str.strip()
        )

        for status, count in statuses.fillna(
            "(Missing)"
        ).value_counts().items():
            full_counts[str(status)] += int(count)

        targets = map_target(statuses)
        issue_dates = parse_issue_dates(chunk["issue_d"])
        periods = issue_dates.dt.to_period("M")

        missing_date = targets.notna() & periods.isna()
        labelled_rows_without_date += int(missing_date.sum())

        eligible = targets.notna() & periods.notna()
        unresolved_rows += int((~targets.notna()).sum())

        for split_name in capacities:
            if split_name == "train":
                mask = (
                    eligible
                    & (periods <= boundaries["train_end"])
                )
            elif split_name == "validation":
                mask = (
                    eligible
                    & (periods > boundaries["train_end"])
                    & (periods <= boundaries["validation_end"])
                )
            else:
                mask = (
                    eligible
                    & (periods > boundaries["validation_end"])
                )

            count = int(mask.sum())

            if count == 0:
                continue

            selected_targets = targets.loc[mask].astype("int8")
            selected_periods = periods.loc[mask]

            split_counts[split_name]["records"] += count
            split_counts[split_name]["defaults"] += int(
                selected_targets.sum()
            )
            split_counts[split_name]["non_defaults"] += int(
                count - selected_targets.sum()
            )

            chunk_min = str(selected_periods.min())
            chunk_max = str(selected_periods.max())

            previous_min = split_counts[split_name]["earliest_month"]
            previous_max = split_counts[split_name]["latest_month"]

            if previous_min is None or chunk_min < previous_min:
                split_counts[split_name]["earliest_month"] = chunk_min

            if previous_max is None or chunk_max > previous_max:
                split_counts[split_name]["latest_month"] = chunk_max

            selected = chunk.loc[
                mask,
                feature_columns,
            ].copy()

            selected["_target"] = selected_targets.to_numpy()
            selected["_issue_month"] = selected_periods.astype(
                "string"
            ).to_numpy()
            selected["_priority"] = rng.random(len(selected))

            reservoirs[split_name] = sample_reservoir(
                reservoirs[split_name],
                selected,
                capacities[split_name],
            )

        print(
            f"Phase 5 scan: {rows_scanned:,} records",
            flush=True,
        )

    samples = {}

    for split_name, reservoir in reservoirs.items():
        if reservoir is None or reservoir.empty:
            raise RuntimeError(
                f"No resolved labelled records found in {split_name}."
            )

        reservoir = reservoir.drop(
            columns=["_priority"],
        )

        reservoir["_target"] = reservoir["_target"].astype("int8")

        if reservoir["_target"].nunique() != 2:
            raise RuntimeError(
                f"The {split_name} sample does not contain both target classes."
            )

        samples[split_name] = reservoir.reset_index(drop=True)

    if rows_scanned != int(discovery["dataset_rows_scanned"]):
        raise RuntimeError(
            "Dataset row count differs from the Phase 5 discovery audit."
        )

    sample_summary = {
        "rows_scanned": rows_scanned,
        "unresolved_rows_excluded": unresolved_rows,
        "labelled_rows_without_valid_issue_date": labelled_rows_without_date,
        "status_counts": dict(full_counts),
        "split_full_counts": split_counts,
        "split_sample_counts": {
            name: {
                "sample_records": len(frame),
                "sample_defaults": int(frame["_target"].sum()),
                "sample_non_defaults": int(
                    (frame["_target"] == 0).sum()
                ),
                "sample_default_rate": float(
                    frame["_target"].mean()
                ),
            }
            for name, frame in samples.items()
        },
        "boundaries": {
            "train_end": str(boundaries["train_end"]),
            "validation_end": str(boundaries["validation_end"]),
            "first_month": str(boundaries["first_month"]),
            "last_month": str(boundaries["last_month"]),
        },
        "sampling": {
            "method": "Deterministic uniform random-priority reservoir sample",
            "seed": random_state,
            "capacities": capacities,
            "natural_class_prevalence_preserved": True,
        },
    }

    return samples, sample_summary


# ------------------------------------------------------------
# 6. MODEL CONFIGURATIONS
# ------------------------------------------------------------

def model_configurations() -> dict[str, list[dict[str, Any]]]:

    return {
        "Logistic Regression": [
            {"C": 0.1},
            {"C": 1.0},
        ],
        "Random Forest": [
            {
                "n_estimators": 150,
                "max_depth": 14,
                "min_samples_leaf": 20,
                "max_features": "sqrt",
            },
            {
                "n_estimators": 200,
                "max_depth": None,
                "min_samples_leaf": 40,
                "max_features": "sqrt",
            },
        ],
        "Gradient Boosting": [
            {
                "n_estimators": 100,
                "learning_rate": 0.05,
                "max_depth": 2,
                "min_samples_leaf": 25,
                "subsample": 0.8,
            },
            {
                "n_estimators": 150,
                "learning_rate": 0.05,
                "max_depth": 2,
                "min_samples_leaf": 25,
                "subsample": 0.8,
            },
        ],
    }


def make_estimator(
    family: str,
    parameters: dict[str, Any],
) -> Any:

    if family == "Logistic Regression":
        return LogisticRegression(
            **parameters,
            class_weight="balanced",
            max_iter=1000,
            solver="lbfgs",
            random_state=RANDOM_STATE,
        )

    if family == "Random Forest":
        return RandomForestClassifier(
            **parameters,
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=RANDOM_STATE,
        )

    if family == "Gradient Boosting":
        return GradientBoostingClassifier(
            **parameters,
            random_state=RANDOM_STATE,
        )

    raise ValueError(f"Unknown model family: {family}")


# ------------------------------------------------------------
# 7. EVALUATION METRICS
# ------------------------------------------------------------

def classification_metrics(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, float]:

    predicted = (probabilities >= threshold).astype("int8")

    return {
        "roc_auc": float(
            roc_auc_score(y_true, probabilities)
        ),
        "pr_auc": float(
            average_precision_score(y_true, probabilities)
        ),
        "accuracy": float(
            accuracy_score(y_true, predicted)
        ),
        "precision": float(
            precision_score(
                y_true,
                predicted,
                zero_division=0,
            )
        ),
        "recall": float(
            recall_score(
                y_true,
                predicted,
                zero_division=0,
            )
        ),
        "f1": float(
            f1_score(
                y_true,
                predicted,
                zero_division=0,
            )
        ),
        "brier_score": float(
            brier_score_loss(y_true, probabilities)
        ),
        "log_loss": float(
            log_loss(
                y_true,
                np.clip(probabilities, 1e-7, 1 - 1e-7),
                labels=[0, 1],
            )
        ),
    }


def choose_f1_threshold(
    y_true: np.ndarray,
    probabilities: np.ndarray,
) -> tuple[float, float]:

    precision, recall, thresholds = precision_recall_curve(
        y_true,
        probabilities,
    )

    if len(thresholds) == 0:
        return 0.5, 0.0

    denominator = precision[:-1] + recall[:-1]

    f1_values = np.divide(
        2 * precision[:-1] * recall[:-1],
        denominator,
        out=np.zeros_like(denominator),
        where=denominator > 0,
    )

    best_index = int(np.argmax(f1_values))

    return (
        float(thresholds[best_index]),
        float(f1_values[best_index]),
    )


# ------------------------------------------------------------
# 8. PLATT PROBABILITY CALIBRATION
# ------------------------------------------------------------

def probability_logit(
    probabilities: np.ndarray,
) -> np.ndarray:

    clipped = np.clip(
        probabilities,
        1e-6,
        1 - 1e-6,
    )

    return np.log(
        clipped / (1 - clipped)
    ).reshape(-1, 1)


def calibrate_probabilities(
    calibrator: LogisticRegression,
    probabilities: np.ndarray,
) -> np.ndarray:

    return calibrator.predict_proba(
        probability_logit(probabilities)
    )[:, 1]


# ------------------------------------------------------------
# 9. FEATURE IMPORTANCE
# ------------------------------------------------------------

def aggregate_feature_importance(
    estimator: Any,
    transformed_names: np.ndarray,
    original_features: list[str],
) -> pd.DataFrame:

    if hasattr(estimator, "feature_importances_"):
        importance = np.asarray(
            estimator.feature_importances_,
            dtype=float,
        )
        importance_type = "Tree impurity importance"
        signed_values = importance.copy()

    elif hasattr(estimator, "coef_"):
        coefficients = np.asarray(
            estimator.coef_[0],
            dtype=float,
        )
        importance = np.abs(coefficients)
        signed_values = coefficients
        importance_type = "Absolute standardized coefficient"

    else:
        raise RuntimeError(
            "Selected estimator does not expose feature importance."
        )

    records = []

    ordered_features = sorted(
        original_features,
        key=len,
        reverse=True,
    )

    for name, value, signed in zip(
        transformed_names,
        importance,
        signed_values,
    ):
        name = str(name)

        base_feature = None

        if name.startswith("missingindicator_"):
            remainder = name.replace(
                "missingindicator_",
                "",
                1,
            )
            for candidate in ordered_features:
                if remainder == candidate:
                    base_feature = candidate
                    break

        if base_feature is None:
            for candidate in ordered_features:
                if (
                    name == candidate
                    or name.startswith(candidate + "_")
                ):
                    base_feature = candidate
                    break

        if base_feature is None:
            base_feature = name

        records.append({
            "feature": base_feature,
            "transformed_feature": name,
            "importance": float(value),
            "signed_coefficient": float(signed),
            "importance_type": importance_type,
        })

    frame = pd.DataFrame(records)

    return (
        frame.sort_values(
            "importance",
            ascending=False,
        )
        .reset_index(drop=True)
    )


# ------------------------------------------------------------
# 10. LEAKAGE AUDIT
# ------------------------------------------------------------

POST_ORIGINATION_FIELDS = {
    "out_prncp",
    "out_prncp_inv",
    "total_pymnt",
    "total_pymnt_inv",
    "total_rec_prncp",
    "total_rec_int",
    "total_rec_late_fee",
    "recoveries",
    "collection_recovery_fee",
    "last_pymnt_d",
    "last_pymnt_amnt",
    "next_pymnt_d",
    "last_credit_pull_d",
    "last_fico_range_low",
    "last_fico_range_high",
    "orig_projected_additional_accrued_interest",
    "hardship_type",
    "hardship_reason",
    "hardship_status",
    "hardship_start_date",
    "hardship_end_date",
    "payment_plan_start_date",
    "hardship_loan_status",
    "hardship_amount",
    "hardship_dpd",
    "hardship_length",
    "hardship_payoff_balance_amount",
    "hardship_last_payment_amount",
    "deferral_term",
    "debt_settlement_flag_date",
    "settlement_status",
    "settlement_date",
    "settlement_amount",
    "settlement_percentage",
    "settlement_term",
    "debt_settlement_flag",
}

FOLLOWUP_REVIEW_FIELDS = {
    "collections_12_mths_ex_med",
    "mths_since_last_major_derog",
    "acc_now_delinq",
    "tot_coll_amt",
    "tot_cur_bal",
    "open_acc_6m",
    "open_act_il",
    "open_il_12m",
    "open_il_24m",
    "mths_since_rcnt_il",
    "total_bal_il",
    "il_util",
    "open_rv_12m",
    "open_rv_24m",
    "max_bal_bc",
    "all_util",
    "total_rev_hi_lim",
    "inq_fi",
    "total_cu_tl",
    "inq_last_12m",
    "acc_open_past_24mths",
    "avg_cur_bal",
    "bc_open_to_buy",
    "bc_util",
    "chargeoff_within_12_mths",
    "delinq_amnt",
    "mo_sin_old_il_acct",
    "mo_sin_old_rev_tl_op",
    "mo_sin_rcnt_rev_tl_op",
    "mo_sin_rcnt_tl",
    "mort_acc",
    "mths_since_recent_bc",
    "mths_since_recent_bc_dlq",
    "mths_since_recent_inq",
    "mths_since_recent_revol_delinq",
    "num_accts_ever_120_pd",
    "num_actv_bc_tl",
    "num_actv_rev_tl",
    "num_bc_sats",
    "num_bc_tl",
    "num_il_tl",
    "num_op_rev_tl",
    "num_rev_accts",
    "num_rev_tl_bal_gt_0",
    "num_sats",
    "num_tl_120dpd_2m",
    "num_tl_30dpd",
    "num_tl_90g_dpd_24m",
    "num_tl_op_past_12m",
    "pct_tl_nvr_dlq",
    "percent_bc_gt_75",
    "pub_rec_bankruptcies",
    "tax_liens",
    "tot_hi_cred_lim",
    "total_bal_ex_mort",
    "total_bc_limit",
    "total_il_high_credit_limit",
}


def build_leakage_audit(
    columns: list[str],
    model_features: list[str],
) -> pd.DataFrame:

    selected = set(model_features)
    rows = []

    for column in columns:

        if column in selected:
            decision = "INCLUDED"
            reason = "Approved application/origination-time predictor."

        elif column == "loan_status":
            decision = "TARGET_ONLY"
            reason = "Observed outcome; never a predictor."

        elif column == "issue_d":
            decision = "TIME_SPLIT_ONLY"
            reason = "Origination month used only for chronological splitting."

        elif column in {"id", "member_id", "url"}:
            decision = "EXCLUDED"
            reason = "Identifier or URL."

        elif column in POST_ORIGINATION_FIELDS:
            decision = "EXCLUDED"
            reason = "Post-origination servicing, payment, recovery or outcome."

        elif column in FOLLOWUP_REVIEW_FIELDS or column in {
            "pymnt_plan",
            "hardship_flag",
        }:
            decision = "EXCLUDED"
            reason = "Timing unconfirmed; point-in-time review required."

        elif column in {
            "p2_fico_midpoint",
            "p2_fico_range_width",
            "fico_range_low",
            "fico_range_high",
        }:
            decision = "EXCLUDED"
            reason = "FICO feature lineage/timing not approved for this baseline."

        elif column == "addr_state":
            decision = "EXCLUDED"
            reason = POLICY_EXCLUDED_FIELDS["addr_state"]

        elif column.startswith("p2_flag_") or column == "p2_duplicate_loan_id_flag":
            decision = "EXCLUDED"
            reason = "Quality diagnostic or duplicate review indicator."

        elif column in {"p2_issue_year", "p2_issue_month"}:
            decision = "EXCLUDED"
            reason = "Issue-date metadata; not a model predictor."

        else:
            decision = "EXCLUDED"
            reason = "Not present in the explicit approved predictor whitelist."

        rows.append({
            "field": column,
            "decision": decision,
            "reason": reason,
        })

    return pd.DataFrame(rows)


# ------------------------------------------------------------
# 11. REPORTING UTILITIES
# ------------------------------------------------------------

def write_json(path: Path, value: dict[str, Any]) -> None:

    path.parent.mkdir(parents=True, exist_ok=True)

    path.write_text(
        json.dumps(
            value,
            indent=2,
            default=lambda obj: (
                obj.item()
                if isinstance(obj, np.generic)
                else str(obj)
            ),
            allow_nan=False,
        ),
        encoding="utf-8",
    )


def create_plots(
    y_test: np.ndarray,
    raw_probabilities: dict[str, np.ndarray],
    calibrated_probabilities: np.ndarray,
    champion_family: str,
    threshold: float,
    feature_importance: pd.DataFrame,
    confusion: np.ndarray,
    calibration_frame: pd.DataFrame,
    output_dir: Path,
) -> None:

    output_dir.mkdir(parents=True, exist_ok=True)

    # ROC curve
    fig, ax = plt.subplots(figsize=(9, 7))

    for name, probabilities in raw_probabilities.items():
        fpr, tpr, _ = roc_curve(y_test, probabilities)
        ax.plot(
            fpr,
            tpr,
            label=f"{name} (AUC={roc_auc_score(y_test, probabilities):.3f})",
        )

    fpr, tpr, _ = roc_curve(y_test, calibrated_probabilities)
    ax.plot(
        fpr,
        tpr,
        linestyle="--",
        label=f"{champion_family} calibrated",
    )

    ax.plot([0, 1], [0, 1], linestyle=":")
    ax.set_title("Phase 5 - ROC Curves")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "roc_curves.png", dpi=150)
    plt.close(fig)

    # Precision-recall curve
    fig, ax = plt.subplots(figsize=(9, 7))

    for name, probabilities in raw_probabilities.items():
        precision, recall, _ = precision_recall_curve(
            y_test,
            probabilities,
        )
        ax.plot(
            recall,
            precision,
            label=f"{name} (AP={average_precision_score(y_test, probabilities):.3f})",
        )

    precision, recall, _ = precision_recall_curve(
        y_test,
        calibrated_probabilities,
    )

    ax.plot(
        recall,
        precision,
        linestyle="--",
        label=f"{champion_family} calibrated",
    )

    ax.set_title("Phase 5 - Precision-Recall Curves")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "precision_recall_curves.png", dpi=150)
    plt.close(fig)

    # Feature importance
    top = feature_importance.head(20).sort_values(
        "importance",
        ascending=True,
    )

    fig, ax = plt.subplots(figsize=(11, 8))
    ax.barh(
        top["feature"],
        top["importance"],
    )
    ax.set_title("Phase 5 - Champion Model Feature Importance")
    ax.set_xlabel("Importance")
    fig.tight_layout()
    fig.savefig(output_dir / "feature_importance.png", dpi=150)
    plt.close(fig)

    # Confusion matrix
    fig, ax = plt.subplots(figsize=(7, 6))
    image = ax.imshow(confusion)
    ax.set_title(
        f"Calibrated Champion Confusion Matrix (threshold={threshold:.3f})"
    )
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("Actual class")
    ax.set_xticks([0, 1], labels=["Non-default", "Default"])
    ax.set_yticks([0, 1], labels=["Non-default", "Default"])

    for row in range(2):
        for column in range(2):
            ax.text(
                column,
                row,
                f"{confusion[row, column]:,}",
                ha="center",
                va="center",
            )

    fig.colorbar(image, ax=ax)
    fig.tight_layout()
    fig.savefig(output_dir / "confusion_matrix.png", dpi=150)
    plt.close(fig)

    # Calibration plot
    fig, ax = plt.subplots(figsize=(8, 7))

    for model_name, group in calibration_frame.groupby("model"):
        ax.plot(
            group["mean_predicted_probability"],
            group["observed_default_rate"],
            marker="o",
            label=model_name,
        )

    ax.plot([0, 1], [0, 1], linestyle=":")
    ax.set_title("Phase 5 - Probability Calibration")
    ax.set_xlabel("Mean Predicted Probability")
    ax.set_ylabel("Observed Default Rate")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "calibration_curve.png", dpi=150)
    plt.close(fig)


# ------------------------------------------------------------
# 12. COMPLETE PHASE 5 PIPELINE
# ------------------------------------------------------------

def run_phase5(
    root: Path,
    train_cap: int = DEFAULT_TRAIN_CAP,
    validation_cap: int = DEFAULT_VALIDATION_CAP,
    test_cap: int = DEFAULT_TEST_CAP,
    chunksize: int = DEFAULT_CHUNK_SIZE,
    random_state: int = RANDOM_STATE,
) -> dict[str, Any]:

    root = Path(root).resolve()

    discovery_path = (
        root / "data" / "analytics" / "phase5"
        / "phase5_data_discovery.json"
    )

    if not discovery_path.is_file():
        raise FileNotFoundError(discovery_path)

    discovery = json.loads(
        discovery_path.read_text(encoding="utf-8")
    )

    dataset_path = Path(discovery["dataset_path"])

    if not dataset_path.is_absolute():
        dataset_path = root / dataset_path

    if not dataset_path.is_file():
        raise FileNotFoundError(dataset_path)

    report_dir = root / "reports" / "phase5"
    model_dir = root / "models" / "phase5"
    processed_dir = root / "data" / "processed" / "phase5"
    analytics_dir = root / "data" / "analytics" / "phase5"

    for directory in (
        report_dir,
        model_dir,
        processed_dir,
        analytics_dir,
    ):
        directory.mkdir(parents=True, exist_ok=True)

    print("\n[1/9] Validating predictor whitelist...")

    columns = discovery["columns"]

    numeric_features, categorical_features, excluded_features = (
        select_model_features(
            columns,
            discovery,
        )
    )

    feature_columns = numeric_features + categorical_features

    print(f"Approved numeric predictors: {len(numeric_features)}")
    print(f"Approved categorical predictors: {len(categorical_features)}")
    print(f"Total approved predictors: {len(feature_columns)}")

    if "addr_state" in feature_columns:
        raise RuntimeError("Geographic proxy field entered the predictor set.")

    forbidden = {
        "loan_status",
        "issue_d",
        "id",
        "member_id",
        "url",
        "recoveries",
        "total_pymnt",
        "last_pymnt_amnt",
        "last_fico_range_low",
        "last_fico_range_high",
        "p2_fico_midpoint",
        "p2_fico_range_width",
    }

    leakage = forbidden.intersection(feature_columns)

    if leakage:
        raise RuntimeError(
            f"Leakage audit failed: {sorted(leakage)}"
        )

    print("\n[2/9] Scanning full dataset and sampling chronological cohorts...")

    samples, sample_summary = load_chronological_samples(
        dataset_path=dataset_path,
        discovery=discovery,
        numeric_features=numeric_features,
        categorical_features=categorical_features,
        train_cap=train_cap,
        validation_cap=validation_cap,
        test_cap=test_cap,
        chunksize=chunksize,
        random_state=random_state,
    )

    for name, details in sample_summary["split_sample_counts"].items():
        print(
            f"{name.title():<12}"
            f"sample={details['sample_records']:,}  "
            f"default_rate={details['sample_default_rate']:.3%}"
        )

    print("\n[3/9] Fitting preprocessing on training data only...")

    train_frame = samples["train"]
    validation_frame = samples["validation"]
    test_frame = samples["test"]

    y_train_all = train_frame["_target"].to_numpy(dtype="int8")
    y_validation = validation_frame["_target"].to_numpy(dtype="int8")
    y_test = test_frame["_target"].to_numpy(dtype="int8")

    X_train_all = prepare_feature_frame(
        train_frame,
        numeric_features,
        categorical_features,
    )

    X_validation_frame = prepare_feature_frame(
        validation_frame,
        numeric_features,
        categorical_features,
    )

    X_test_frame = prepare_feature_frame(
        test_frame,
        numeric_features,
        categorical_features,
    )

    # The calibration sample is held out from classifier fitting.
    X_train_core, X_calibration, y_train_core, y_calibration = (
        train_test_split(
            X_train_all,
            y_train_all,
            test_size=0.15,
            random_state=random_state,
            stratify=y_train_all,
        )
    )

    preprocessor = build_preprocessor(
        numeric_features,
        categorical_features,
    )

    X_train = np.asarray(
        preprocessor.fit_transform(X_train_core),
        dtype=np.float32,
    )

    X_calibration_encoded = np.asarray(
        preprocessor.transform(X_calibration),
        dtype=np.float32,
    )

    X_validation = np.asarray(
        preprocessor.transform(X_validation_frame),
        dtype=np.float32,
    )

    X_test = np.asarray(
        preprocessor.transform(X_test_frame),
        dtype=np.float32,
    )

    print(f"Training matrix: {X_train.shape}")
    print(f"Validation matrix: {X_validation.shape}")
    print(f"Test matrix: {X_test.shape}")

    print("\n[4/9] Tuning three model families on validation PR-AUC...")

    configurations = model_configurations()
    tuning_rows = []
    best_models = {}
    best_validation_metrics = {}

    raw_test_probabilities = {}

    for family, candidates in configurations.items():

        family_best_score = -1.0
        family_best_model = None
        family_best_metrics = None
        family_best_parameters = None

        print(f"\nTraining {family}...")

        for candidate_number, parameters in enumerate(
            candidates,
            start=1,
        ):
            model = make_estimator(
                family,
                parameters,
            )

            started = time.perf_counter()

            if family == "Gradient Boosting":
                weights = compute_sample_weight(
                    class_weight="balanced",
                    y=y_train_core,
                )
                model.fit(
                    X_train,
                    y_train_core,
                    sample_weight=weights,
                )
            else:
                model.fit(
                    X_train,
                    y_train_core,
                )

            elapsed = time.perf_counter() - started

            validation_probabilities = model.predict_proba(
                X_validation
            )[:, 1]

            metrics = classification_metrics(
                y_validation,
                validation_probabilities,
                threshold=0.5,
            )

            tuning_rows.append({
                "model_family": family,
                "candidate": candidate_number,
                "parameters": json.dumps(
                    parameters,
                    sort_keys=True,
                ),
                "fit_seconds": elapsed,
                **{
                    f"validation_{key}": value
                    for key, value in metrics.items()
                },
            })

            print(
                f"  Candidate {candidate_number}: "
                f"PR-AUC={metrics['pr_auc']:.5f}, "
                f"ROC-AUC={metrics['roc_auc']:.5f}, "
                f"time={elapsed:.1f}s"
            )

            # Model selection uses validation PR-AUC only.
            if metrics["pr_auc"] > family_best_score:
                family_best_score = metrics["pr_auc"]
                family_best_model = model
                family_best_metrics = metrics
                family_best_parameters = parameters

        if family_best_model is None:
            raise RuntimeError(
                f"No candidate successfully trained for {family}."
            )

        best_models[family] = family_best_model
        best_validation_metrics[family] = {
            **family_best_metrics,
            "parameters": family_best_parameters,
        }

    tuning_frame = pd.DataFrame(tuning_rows)

    tuning_frame.to_csv(
        report_dir / "hyperparameter_tuning_results.csv",
        index=False,
    )

    print("\n[5/9] Evaluating selected family models on untouched test data...")

    comparison_rows = []
    champion_family = max(
        best_validation_metrics,
        key=lambda name: best_validation_metrics[name]["pr_auc"],
    )

    for family, model in best_models.items():

        probabilities = model.predict_proba(X_test)[:, 1]
        raw_test_probabilities[family] = probabilities

        metrics = classification_metrics(
            y_test,
            probabilities,
            threshold=0.5,
        )

        comparison_rows.append({
            "model_family": family,
            "selected_by": "Validation PR-AUC",
            "validation_pr_auc": best_validation_metrics[family]["pr_auc"],
            "test_threshold": 0.5,
            **{
                f"test_{key}": value
                for key, value in metrics.items()
            },
        })

        print(
            f"{family}: "
            f"test PR-AUC={metrics['pr_auc']:.5f}; "
            f"test ROC-AUC={metrics['roc_auc']:.5f}"
        )

    print(f"\nChampion selected using validation PR-AUC: {champion_family}")

    print("\n[6/9] Calibrating champion probabilities...")

    champion_model = best_models[champion_family]

    calibration_raw = champion_model.predict_proba(
        X_calibration_encoded
    )[:, 1]

    # Independent calibration records were not used to fit the champion.
    platt_calibrator = LogisticRegression(
        C=1000.0,
        max_iter=500,
        solver="lbfgs",
        random_state=random_state,
    )

    platt_calibrator.fit(
        probability_logit(calibration_raw),
        y_calibration,
    )

    validation_raw = champion_model.predict_proba(
        X_validation
    )[:, 1]

    validation_calibrated = calibrate_probabilities(
        platt_calibrator,
        validation_raw,
    )

    threshold, validation_best_f1 = choose_f1_threshold(
        y_validation,
        validation_calibrated,
    )

    print(f"Selected probability threshold: {threshold:.5f}")
    print(f"Validation F1 at selected threshold: {validation_best_f1:.5f}")

    print("\n[7/9] Evaluating calibrated champion on the untouched test set...")

    champion_raw_test = raw_test_probabilities[champion_family]

    calibrated_test = calibrate_probabilities(
        platt_calibrator,
        champion_raw_test,
    )

    final_metrics = classification_metrics(
        y_test,
        calibrated_test,
        threshold=threshold,
    )

    predicted_test = (
        calibrated_test >= threshold
    ).astype("int8")

    confusion = confusion_matrix(
        y_test,
        predicted_test,
        labels=[0, 1],
    )

    confusion_frame = pd.DataFrame(
        confusion,
        index=["actual_non_default", "actual_default"],
        columns=["predicted_non_default", "predicted_default"],
    )

    confusion_frame.to_csv(
        report_dir / "confusion_matrix.csv",
    )

    class_report = classification_report(
        y_test,
        predicted_test,
        labels=[0, 1],
        target_names=["Non-default", "Default"],
        output_dict=True,
        zero_division=0,
    )

    pd.DataFrame(class_report).transpose().to_csv(
        report_dir / "classification_report.csv",
    )

    comparison_rows.append({
        "model_family": f"{champion_family} - Calibrated",
        "selected_by": "Validation PR-AUC",
        "validation_pr_auc": best_validation_metrics[champion_family]["pr_auc"],
        "test_threshold": threshold,
        **{
            f"test_{key}": value
            for key, value in final_metrics.items()
        },
    })

    comparison_frame = pd.DataFrame(comparison_rows)

    comparison_frame.to_csv(
        report_dir / "model_comparison.csv",
        index=False,
    )

    print(
        f"Calibrated champion test PR-AUC: "
        f"{final_metrics['pr_auc']:.5f}"
    )
    print(
        f"Calibrated champion test ROC-AUC: "
        f"{final_metrics['roc_auc']:.5f}"
    )
    print(
        f"Calibrated champion test F1: "
        f"{final_metrics['f1']:.5f}"
    )

    print("\n[8/9] Generating feature importance and calibration diagnostics...")

    transformed_names = preprocessor.get_feature_names_out()

    feature_importance = aggregate_feature_importance(
        champion_model,
        transformed_names,
        feature_columns,
    )

    feature_importance.to_csv(
        report_dir / "feature_importance.csv",
        index=False,
    )

    # Test-set calibration diagnostics.
    calibration_rows = []

    for model_name, probabilities in [
        ("Champion - Raw", champion_raw_test),
        ("Champion - Calibrated", calibrated_test),
    ]:
        fraction_positive, mean_predicted = __import__(
            "sklearn.calibration",
            fromlist=["calibration_curve"],
        ).calibration_curve(
            y_test,
            probabilities,
            n_bins=10,
            strategy="quantile",
        )

        for index, (mean_value, observed_value) in enumerate(
            zip(mean_predicted, fraction_positive),
            start=1,
        ):
            calibration_rows.append({
                "model": model_name,
                "bin": index,
                "mean_predicted_probability": float(mean_value),
                "observed_default_rate": float(observed_value),
            })

    calibration_frame = pd.DataFrame(calibration_rows)

    calibration_frame.to_csv(
        report_dir / "calibration_curve.csv",
        index=False,
    )

    leakage_frame = build_leakage_audit(
        columns,
        feature_columns,
    )

    leakage_frame.to_csv(
        report_dir / "leakage_audit.csv",
        index=False,
    )

    eligibility_rows = []

    for feature in numeric_features:
        eligibility_rows.append({
            "feature": feature,
            "feature_type": "numeric",
            "availability": (
                "issuance"
                if feature in ISSUANCE_NUMERIC
                else "application"
            ),
            "decision": "INCLUDED",
            "reason": "Explicit Phase 2 predictor whitelist.",
        })

    for feature in categorical_features:
        eligibility_rows.append({
            "feature": feature,
            "feature_type": "categorical",
            "availability": (
                "issuance"
                if feature in ISSUANCE_CATEGORICAL
                else "application"
            ),
            "decision": "INCLUDED",
            "reason": "Explicit Phase 2 predictor whitelist.",
        })

    eligibility_rows.extend(excluded_features)

    pd.DataFrame(eligibility_rows).to_csv(
        report_dir / "feature_eligibility.csv",
        index=False,
    )

    create_plots(
        y_test=y_test,
        raw_probabilities=raw_test_probabilities,
        calibrated_probabilities=calibrated_test,
        champion_family=champion_family,
        threshold=threshold,
        feature_importance=feature_importance,
        confusion=confusion,
        calibration_frame=calibration_frame,
        output_dir=report_dir / "plots",
    )

    # Save model artifacts.
    artifact_common = {
        "phase": 5,
        "project": "LendScope 360",
        "preprocessor": preprocessor,
        "numeric_features": numeric_features,
        "categorical_features": categorical_features,
        "feature_columns": feature_columns,
        "target_mapping": TARGET_MAP,
        "target_definition": (
            "Fully Paid=0; Charged Off/Default=1; unresolved excluded."
        ),
        "scoring_context": (
            "Historical origination-time loan outcome classifier; "
            "not a fixed-horizon regulatory PD model."
        ),
        "random_state": random_state,
    }

    for family, model in best_models.items():
        safe_name = (
            family.lower()
            .replace(" ", "_")
        )

        bundle = {
            **artifact_common,
            "model_family": family,
            "estimator": model,
            "calibrator": None,
            "decision_threshold": 0.5,
        }

        joblib.dump(
            bundle,
            model_dir / f"{safe_name}.joblib",
            compress=3,
        )

    champion_bundle = {
        **artifact_common,
        "model_family": champion_family,
        "estimator": champion_model,
        "calibrator": platt_calibrator,
        "calibration_method": "Platt scaling on independent calibration sample",
        "calibration_input": "Logit of raw positive-class probability",
        "decision_threshold": threshold,
        "validation_f1_at_threshold": validation_best_f1,
        "test_metrics": final_metrics,
    }

    joblib.dump(
        champion_bundle,
        model_dir / "champion_calibrated.joblib",
        compress=3,
    )

    # Save model run metadata.
    sample_summary["model_selection"] = {
        "selection_metric": "Validation PR-AUC",
        "champion_family": champion_family,
        "champion_validation_metrics": best_validation_metrics[
            champion_family
        ],
        "threshold_selection": "Maximum validation F1 after calibration",
        "decision_threshold": threshold,
        "calibration": "Platt scaling using an independent training-period holdout",
    }

    write_json(
        analytics_dir / "phase5_data_split_summary.json",
        sample_summary,
    )

    print("\n[9/9] Writing model card and evaluation report...")

    summary = {
        "phase": 5,
        "status": "completed",
        "dataset": str(dataset_path.relative_to(root)),
        "rows_scanned": sample_summary["rows_scanned"],
        "resolved_rows_by_split": sample_summary["split_full_counts"],
        "sample_counts": sample_summary["split_sample_counts"],
        "feature_count": len(feature_columns),
        "numeric_feature_count": len(numeric_features),
        "categorical_feature_count": len(categorical_features),
        "feature_columns": feature_columns,
        "excluded_geographic_fields": list(POLICY_EXCLUDED_FIELDS),
        "excluded_fico_fields": LINEAGE_PENDING_FIELDS,
        "champion_family": champion_family,
        "validation_threshold": threshold,
        "validation_f1_at_threshold": validation_best_f1,
        "test_metrics": final_metrics,
        "target_mapping": TARGET_MAP,
        "unresolved_rows_excluded": sample_summary[
            "unresolved_rows_excluded"
        ],
        "test_was_used_for_model_selection": False,
        "source_dataset_modified": False,
        "models_saved": [
            "logistic_regression.joblib",
            "random_forest.joblib",
            "gradient_boosting.joblib",
            "champion_calibrated.joblib",
        ],
    }

    write_json(
        report_dir / "phase5_summary.json",
        summary,
    )

    feature_table = feature_importance.head(15)[
        ["feature", "importance"]
    ].to_string(index=False)

    evaluation_report = f"""
# LendScope 360 - Phase 5 Model Evaluation

## Project scope

Historical loan outcome classification using application-time and
loan-origination-time information.

This model does not estimate a fixed-horizon regulatory probability of
default and is not an expected-credit-loss calculation.

## Dataset

- Dataset: `{dataset_path.name}`
- Records scanned: {sample_summary['rows_scanned']:,}
- Resolved records: {sum(x['records'] for x in sample_summary['split_full_counts'].values()):,}
- Unresolved records excluded: {sample_summary['unresolved_rows_excluded']:,}
- Predictor count: {len(feature_columns)}
- Numeric predictors: {len(numeric_features)}
- Categorical predictors: {len(categorical_features)}

## Target definition

- Fully Paid = 0
- Does not meet credit policy - Fully Paid = 0
- Charged Off = 1
- Does not meet credit policy - Charged Off = 1
- Default = 1
- Current, late, grace-period and other unresolved outcomes are excluded.

## Chronological splitting

- Training end: {sample_summary['boundaries']['train_end']}
- Validation end: {sample_summary['boundaries']['validation_end']}
- Test end: {sample_summary['boundaries']['last_month']}

The test cohort was not used for hyperparameter tuning, model selection,
calibration or threshold selection.

## Models

- Logistic Regression
- Random Forest
- Gradient Boosting

Hyperparameter selection used validation PR-AUC.

## Champion model

- Selected family: {champion_family}
- Calibrated probability threshold: {threshold:.5f}
- Calibration: Platt scaling using an independent training-period holdout.

## Final test metrics

| Metric | Value |
|---|---:|
| ROC-AUC | {final_metrics['roc_auc']:.5f} |
| PR-AUC | {final_metrics['pr_auc']:.5f} |
| Accuracy | {final_metrics['accuracy']:.5f} |
| Precision | {final_metrics['precision']:.5f} |
| Recall | {final_metrics['recall']:.5f} |
| F1 | {final_metrics['f1']:.5f} |
| Brier score | {final_metrics['brier_score']:.5f} |
| Log loss | {final_metrics['log_loss']:.5f} |

## Feature importance

{feature_table}

## Leakage safeguards

- Loan status is the target only.
- Issue date is used only for chronological splitting.
- Identifiers are excluded.
- Payment and recovery fields are excluded.
- Hardship, settlement and servicing fields are excluded.
- Timing-unconfirmed follow-up features are excluded.
- FICO engineered features remain excluded pending lineage review.
- Geographic state is excluded from the baseline model.
- Quality flags and duplicate identifiers are excluded.

## Interpretation limitations

1. Only resolved historical loans are modelled.
2. Unresolved recent vintages are excluded from the target cohort.
3. Historical outcome labels reflect the observed snapshot, not a fixed
   common performance horizon.
4. Resolution selection can create vintage and maturity bias.
5. Sampling is used for local model execution; the natural class prevalence
   is retained within each sampled split.
6. This is a research and portfolio-analytics model, not a lending approval
   recommendation or regulatory risk estimate.

## Artifacts

- `models/phase5/logistic_regression.joblib`
- `models/phase5/random_forest.joblib`
- `models/phase5/gradient_boosting.joblib`
- `models/phase5/champion_calibrated.joblib`
- `reports/phase5/model_comparison.csv`
- `reports/phase5/hyperparameter_tuning_results.csv`
- `reports/phase5/feature_importance.csv`
- `reports/phase5/leakage_audit.csv`
- `reports/phase5/calibration_curve.csv`
- `reports/phase5/confusion_matrix.csv`
- `reports/phase5/plots/`
"""

    (report_dir / "phase5_evaluation_report.md").write_text(
        evaluation_report,
        encoding="utf-8",
    )

    model_card = f"""
# LendScope 360 - Phase 5 Model Card

## Model identity

- Champion: {champion_family}
- Type: Binary supervised classification
- Framework: Scikit-learn
- Calibration: Platt scaling
- Target: Historical resolved loan outcome

## Intended use

Exploratory portfolio risk ranking and historical outcome analysis for
loans with application/origination attributes available.

## Out-of-scope uses

- Fixed-horizon regulatory PD
- Expected credit loss calculations
- Automated loan approval or rejection
- Claims of regulatory compliance
- Claims of fairness without separate fairness testing

## Prediction target

Default = Charged Off or Default.
Non-default = Fully Paid.
Unresolved outcomes are excluded.

The two "Does not meet the credit policy" terminal variants are mapped
according to their explicit Fully Paid or Charged Off suffix.

## Feature availability

The baseline uses approved application-time and origination-time features.
It is not a pre-approval model because grade, subgrade, interest rate and
funded-loan attributes may only be available after terms are established.

## Validation

Chronological 70/15/15 issue-month split.
Hyperparameters selected with validation PR-AUC.
Calibration fitted on an independent training-period holdout.
Decision threshold selected on validation F1.
Test used only for final evaluation.

## Fairness and governance

Geographic state is excluded from the baseline feature set.
This does not establish that the remaining variables are free of proxy
effects. Further fairness, stability, monitoring and legal reviews are
required before any real-world lending use.

## Known limitations

- Resolved-loan selection bias
- Vintage maturity differences
- Historical snapshot outcome definitions
- Local execution sample caps
- FICO engineered feature lineage remains unresolved

## Champion test metrics

{json.dumps(final_metrics, indent=2)}
"""

    (report_dir / "phase5_model_card.md").write_text(
        model_card,
        encoding="utf-8",
    )

    print("\nPHASE 5 MODELLING PIPELINE COMPLETED")

    return summary


# ------------------------------------------------------------
# 13. COMMAND LINE INTERFACE
# ------------------------------------------------------------

def main() -> None:

    parser = argparse.ArgumentParser(
        description="LendScope 360 Phase 5 credit risk modelling."
    )

    parser.add_argument(
        "--root",
        type=Path,
        default=Path.cwd(),
    )

    parser.add_argument(
        "--train-cap",
        type=int,
        default=DEFAULT_TRAIN_CAP,
    )

    parser.add_argument(
        "--validation-cap",
        type=int,
        default=DEFAULT_VALIDATION_CAP,
    )

    parser.add_argument(
        "--test-cap",
        type=int,
        default=DEFAULT_TEST_CAP,
    )

    parser.add_argument(
        "--chunksize",
        type=int,
        default=DEFAULT_CHUNK_SIZE,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=RANDOM_STATE,
    )

    args = parser.parse_args()

    result = run_phase5(
        root=args.root,
        train_cap=args.train_cap,
        validation_cap=args.validation_cap,
        test_cap=args.test_cap,
        chunksize=args.chunksize,
        random_state=args.seed,
    )

    print("\nFinal Phase 5 summary:")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
