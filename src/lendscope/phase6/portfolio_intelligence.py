from __future__ import annotations

import argparse
import gzip
import json
import os
import uuid

from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


# ============================================================
# LENDSCOPE 360 - PHASE 6
# RISK SEGMENTATION & PORTFOLIO INTELLIGENCE
# ============================================================

DEFAULT_CHUNK_SIZE = 100_000

MIN_VALIDATION_BAND_SHARE = 0.10
MIN_TEST_BAND_SHARE = 0.05

CANDIDATE_QUANTILES = np.linspace(0.05, 0.95, 37)

RISK_ORDER = ["Low", "Medium", "High"]


# ------------------------------------------------------------
# 1. DATE AND COHORT HELPERS
# ------------------------------------------------------------

def parse_issue_dates(values: pd.Series) -> pd.Series:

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


def cohort_labels(
    issue_dates: pd.Series,
    boundaries: dict[str, str],
) -> pd.Series:

    dates = parse_issue_dates(issue_dates)
    periods = dates.dt.to_period("M")

    train_end = pd.Period(
        boundaries["train_end"],
        freq="M",
    )

    validation_end = pd.Period(
        boundaries["validation_end"],
        freq="M",
    )

    result = pd.Series(
        "unknown_date",
        index=issue_dates.index,
        dtype="string",
    )

    valid = periods.notna()

    result.loc[valid & (periods <= train_end)] = "train"

    result.loc[
        valid
        & (periods > train_end)
        & (periods <= validation_end)
    ] = "validation"

    result.loc[
        valid & (periods > validation_end)
    ] = "test"

    return result


# ------------------------------------------------------------
# 2. DATA-DRIVEN THRESHOLD DERIVATION
# ------------------------------------------------------------

def derive_risk_thresholds(
    validation_probabilities: np.ndarray,
    validation_outcomes: np.ndarray,
) -> dict[str, Any]:

    probabilities = np.asarray(
        validation_probabilities,
        dtype=float,
    )

    outcomes = np.asarray(
        validation_outcomes,
        dtype=int,
    )

    valid = (
        np.isfinite(probabilities)
        & np.isin(outcomes, [0, 1])
        & (probabilities >= 0)
        & (probabilities <= 1)
    )

    probabilities = probabilities[valid]
    outcomes = outcomes[valid]

    if len(probabilities) < 300:
        raise RuntimeError(
            "Insufficient resolved validation records for risk segmentation."
        )

    if np.unique(outcomes).size != 2:
        raise RuntimeError(
            "Validation cohort does not contain both outcome classes."
        )

    overall_default_rate = float(outcomes.mean())

    quantile_candidates = np.unique(
        np.quantile(
            probabilities,
            CANDIDATE_QUANTILES,
        )
    )

    if len(quantile_candidates) < 3:
        raise RuntimeError(
            "Insufficient distinct probability scores to derive thresholds."
        )

    best = None
    total = len(probabilities)

    # Test every ordered pair of candidate thresholds.
    for lower_index in range(len(quantile_candidates) - 1):

        lower_threshold = float(
            quantile_candidates[lower_index]
        )

        for upper_index in range(
            lower_index + 1,
            len(quantile_candidates),
        ):

            upper_threshold = float(
                quantile_candidates[upper_index]
            )

            bands = np.where(
                probabilities <= lower_threshold,
                0,
                np.where(
                    probabilities <= upper_threshold,
                    1,
                    2,
                ),
            )

            band_counts = np.bincount(
                bands,
                minlength=3,
            )

            if np.any(band_counts == 0):
                continue

            band_shares = band_counts / total

            if np.any(
                band_shares < MIN_VALIDATION_BAND_SHARE
            ):
                continue

            rates = []

            for band_number in range(3):
                rates.append(
                    float(
                        outcomes[bands == band_number].mean()
                    )
                )

            # Validation must demonstrate strictly increasing
            # observed default rates across risk bands.
            if not (
                rates[0] < rates[1] < rates[2]
            ):
                continue

            # Weighted between-band variance in historical
            # default rates. Higher values mean better separation.
            objective = float(
                sum(
                    band_counts[i] / total
                    * (rates[i] - overall_default_rate) ** 2
                    for i in range(3)
                )
            )

            if best is None or objective > best["objective"]:

                best = {
                    "lower_threshold": lower_threshold,
                    "upper_threshold": upper_threshold,
                    "counts": band_counts.tolist(),
                    "shares": band_shares.tolist(),
                    "default_rates": rates,
                    "objective": objective,
                }

    if best is None:
        raise RuntimeError(
            "No three-band partition satisfied validation support "
            "and increasing historical default-rate requirements. "
            "Do not substitute arbitrary probability thresholds."
        )

    return {
        "method": (
            "Exhaustive two-cutoff search over validation-score quantiles. "
            "Select the partition maximizing weighted between-band "
            "variance in observed historical default rates."
        ),
        "candidate_quantiles": CANDIDATE_QUANTILES.tolist(),
        "minimum_validation_band_share": MIN_VALIDATION_BAND_SHARE,
        "lower_threshold": best["lower_threshold"],
        "upper_threshold": best["upper_threshold"],
        "validation_band_counts": best["counts"],
        "validation_band_shares": best["shares"],
        "validation_observed_default_rates": best["default_rates"],
        "overall_validation_default_rate": overall_default_rate,
        "objective_score": best["objective"],
        "risk_band_order": RISK_ORDER,
        "validation_ordering_passed": True,
        "threshold_source": "Resolved chronological validation cohort only",
        "test_data_used_for_threshold_selection": False,
    }


def assign_risk_band(
    probabilities: np.ndarray,
    lower_threshold: float,
    upper_threshold: float,
) -> np.ndarray:

    values = np.asarray(
        probabilities,
        dtype=float,
    )

    return np.where(
        values <= lower_threshold,
        "Low",
        np.where(
            values <= upper_threshold,
            "Medium",
            "High",
        ),
    )


# ------------------------------------------------------------
# 3. CONFIDENCE INTERVAL
# ------------------------------------------------------------

def wilson_interval(
    successes: int,
    total: int,
    z: float = 1.959963984540054,
) -> tuple[float | None, float | None]:

    if total <= 0:
        return None, None

    rate = successes / total
    denominator = 1 + z * z / total

    centre = (
        rate + z * z / (2 * total)
    ) / denominator

    radius = (
        z
        * np.sqrt(
            rate * (1 - rate) / total
            + z * z / (4 * total * total)
        )
        / denominator
    )

    return (
        float(max(0.0, centre - radius)),
        float(min(1.0, centre + radius)),
    )


# ------------------------------------------------------------
# 4. STREAMING VALIDATION COHORT EXTRACTION
# ------------------------------------------------------------

def collect_validation_records(
    score_path: Path,
    boundaries: dict[str, str],
    chunksize: int,
) -> pd.DataFrame:

    columns = [
        "issue_d",
        "predicted_default_probability",
        "observed_default_outcome",
    ]

    parts = []
    rows_read = 0

    print("\n[1/5] Extracting resolved validation outcomes...")

    for chunk in pd.read_csv(
        score_path,
        compression="infer",
        usecols=columns,
        chunksize=chunksize,
        low_memory=False,
    ):

        labels = cohort_labels(
            chunk["issue_d"],
            boundaries,
        )

        outcomes = pd.to_numeric(
            chunk["observed_default_outcome"],
            errors="coerce",
        )

        probabilities = pd.to_numeric(
            chunk["predicted_default_probability"],
            errors="coerce",
        )

        mask = (
            labels.eq("validation")
            & outcomes.isin([0, 1])
            & probabilities.notna()
        )

        if mask.any():

            parts.append(
                pd.DataFrame({
                    "probability": probabilities.loc[mask].to_numpy(),
                    "outcome": outcomes.loc[mask].astype(int).to_numpy(),
                })
            )

        rows_read += len(chunk)

        if rows_read % (chunksize * 5) == 0:
            print(
                f"Scanned {rows_read:,} scoring records...",
                flush=True,
            )

    if not parts:
        raise RuntimeError(
            "No resolved validation records were extracted."
        )

    return pd.concat(
        parts,
        ignore_index=True,
    )


# ------------------------------------------------------------
# 5. AGGREGATION
# ------------------------------------------------------------

def update_aggregates(
    frame: pd.DataFrame,
    keys: list[str],
    accumulator: dict,
) -> None:

    work = frame.copy()

    for key in keys:
        work[key] = (
            work[key]
            .astype("string")
            .fillna("(Missing)")
        )

    work["_probability"] = pd.to_numeric(
        work["predicted_default_probability"],
        errors="coerce",
    )

    work["_funded"] = pd.to_numeric(
        work["funded_amnt"],
        errors="coerce",
    ).fillna(0)

    work["_outcome"] = pd.to_numeric(
        work["observed_default_outcome"],
        errors="coerce",
    )

    work["_resolved"] = work["_outcome"].notna()
    work["_default"] = work["_outcome"].fillna(0)

    work["_weighted_exposure"] = (
        work["_funded"] * work["_probability"]
    )

    grouped = work.groupby(
        keys,
        dropna=False,
        observed=True,
    )

    for group_key, group in grouped:

        if not isinstance(group_key, tuple):
            group_key = (group_key,)

        key = tuple(str(value) for value in group_key)

        item = accumulator[key]

        item["loan_count"] += len(group)

        item["resolved_count"] += int(
            group["_resolved"].sum()
        )

        item["observed_defaults"] += int(
            group["_default"].sum()
        )

        item["predicted_probability_sum"] += float(
            group["_probability"].sum()
        )

        item["funded_principal_usd"] += float(
            group["_funded"].sum()
        )

        item["probability_weighted_funded_principal_usd"] += float(
            group["_weighted_exposure"].sum()
        )


def create_aggregate_table(
    accumulator: dict,
    keys: list[str],
    total_records: int,
) -> pd.DataFrame:

    rows = []

    for group_key, values in accumulator.items():

        count = values["loan_count"]
        resolved = values["resolved_count"]
        defaults = values["observed_defaults"]

        row = {
            field: value
            for field, value in zip(keys, group_key)
        }

        row.update({
            "loan_count": count,
            "portfolio_share_pct": (
                100.0 * count / total_records
                if total_records else 0.0
            ),
            "resolved_count": resolved,
            "observed_defaults": defaults,
            "observed_default_rate_pct": (
                100.0 * defaults / resolved
                if resolved else np.nan
            ),
            "mean_predicted_default_probability_pct": (
                100.0
                * values["predicted_probability_sum"]
                / count
                if count else np.nan
            ),
            "funded_principal_usd": (
                values["funded_principal_usd"]
            ),
            "probability_weighted_funded_principal_usd": (
                values["probability_weighted_funded_principal_usd"]
            ),
            "exposure_weighted_predicted_probability_pct": (
                100.0
                * values["probability_weighted_funded_principal_usd"]
                / values["funded_principal_usd"]
                if values["funded_principal_usd"] > 0
                else np.nan
            ),
        })

        rows.append(row)

    result = pd.DataFrame(rows)

    if not result.empty:
        sort_columns = [
            column for column in keys
            if column in result.columns
        ] + ["loan_count"]

        result = result.sort_values(
            sort_columns,
            ascending=[True] * len(keys) + [False],
        ).reset_index(drop=True)

    return result


def new_accumulator() -> dict:

    return defaultdict(lambda: {
        "loan_count": 0,
        "resolved_count": 0,
        "observed_defaults": 0,
        "predicted_probability_sum": 0.0,
        "funded_principal_usd": 0.0,
        "probability_weighted_funded_principal_usd": 0.0,
    })


# ------------------------------------------------------------
# 6. VALIDATE RISK BANDS ON TEST COHORT
# ------------------------------------------------------------

def validate_test_ordering(
    summary: pd.DataFrame,
) -> dict[str, Any]:

    test = summary.loc[
        summary["cohort_split"].eq("test")
    ].copy()

    test = test.set_index("risk_band").reindex(
        RISK_ORDER
    )

    test = test.reset_index()

    counts = test["resolved_count"].fillna(0).astype(int)

    total = int(counts.sum())

    if total == 0:
        return {
            "passed": False,
            "reason": "No resolved test outcomes available.",
        }

    shares = counts / total

    rates = test[
        "observed_default_rate_pct"
    ].to_numpy(dtype=float) / 100.0

    valid_counts = (
        counts > 0
    ).all() and (
        shares >= MIN_TEST_BAND_SHARE
    ).all()

    ordered = (
        np.isfinite(rates).all()
        and rates[0] < rates[1] < rates[2]
    )

    return {
        "passed": bool(valid_counts and ordered),
        "test_band_ordering_passed": bool(ordered),
        "minimum_test_support_passed": bool(valid_counts),
        "minimum_test_band_share": MIN_TEST_BAND_SHARE,
        "resolved_test_counts": counts.tolist(),
        "observed_test_default_rates": rates.tolist(),
        "risk_band_order": RISK_ORDER,
        "reason": (
            "Independent test cohort confirms increasing observed "
            "default rates and minimum support."
            if valid_counts and ordered
            else "Independent test cohort did not confirm all "
            "risk band support and ordering requirements."
        ),
    }


# ------------------------------------------------------------
# 7. COMPLETE PORTFOLIO INTELLIGENCE PIPELINE
# ------------------------------------------------------------

def run_portfolio_intelligence(
    root: Path,
    chunksize: int = DEFAULT_CHUNK_SIZE,
) -> dict[str, Any]:

    root = Path(root).resolve()

    if chunksize <= 0:
        raise ValueError("chunksize must be positive.")

    score_path = (
        root / "data" / "processed" / "phase6"
        / "loan_level_risk_scores.csv.gz"
    )

    scoring_summary_path = (
        root / "reports" / "phase6"
        / "phase6_scoring_summary.json"
    )

    split_path = (
        root / "data" / "analytics" / "phase5"
        / "phase5_data_split_summary.json"
    )

    for path in (
        score_path,
        scoring_summary_path,
        split_path,
    ):
        if not path.is_file():
            raise FileNotFoundError(path)

    scoring_metadata = json.loads(
        scoring_summary_path.read_text(encoding="utf-8")
    )

    split_data = json.loads(
        split_path.read_text(encoding="utf-8")
    )

    boundaries = split_data["boundaries"]

    report_dir = root / "reports" / "phase6"
    analytics_dir = root / "data" / "analytics" / "phase6"
    processed_dir = root / "data" / "processed" / "phase6"

    for directory in (
        report_dir,
        analytics_dir,
        processed_dir,
    ):
        directory.mkdir(
            parents=True,
            exist_ok=True,
        )

    print("\n[1/5] Extracting validation cohort...")

    validation = collect_validation_records(
        score_path,
        boundaries,
        chunksize,
    )

    print(
        "Resolved validation records:",
        f"{len(validation):,}",
    )

    print(
        "Validation default rate:",
        f"{validation['outcome'].mean():.4%}",
    )

    print("\n[2/5] Deriving evidence-based risk thresholds...")

    threshold_result = derive_risk_thresholds(
        validation["probability"].to_numpy(),
        validation["outcome"].to_numpy(),
    )

    lower_threshold = threshold_result["lower_threshold"]
    upper_threshold = threshold_result["upper_threshold"]

    print(f"Low/Medium cutoff: {lower_threshold:.8f}")
    print(f"Medium/High cutoff: {upper_threshold:.8f}")

    for band, rate, share in zip(
        RISK_ORDER,
        threshold_result["validation_observed_default_rates"],
        threshold_result["validation_band_shares"],
    ):
        print(
            f"{band:<8} "
            f"default_rate={rate:.3%} "
            f"validation_share={share:.2%}"
        )

    print("\n[3/5] Scoring all risk bands and aggregating portfolio...")

    grouped_accumulators = {
        "portfolio_by_risk_band": new_accumulator(),
        "by_grade": new_accumulator(),
        "by_purpose": new_accumulator(),
        "by_geography": new_accumulator(),
        "by_cohort_and_band": new_accumulator(),
    }

    input_columns = [
        "loan_id",
        "issue_d",
        "grade",
        "purpose",
        "addr_state",
        "funded_amnt",
        "actual_loan_status",
        "observed_default_outcome",
        "outcome_resolved",
        "predicted_default_probability",
        "predicted_non_default_probability",
        "predicted_default_at_model_threshold",
        "model_decision_threshold",
        "scoring_run_id",
        "scored_at_utc",
        "model_version",
        "model_family",
        "model_artifact_sha256",
    ]

    output_path = (
        processed_dir
        / "loan_level_risk_scores_segmented.csv.gz"
    )

    temporary_path = output_path.with_name(
        f".{output_path.name}.{uuid.uuid4().hex}.tmp"
    )

    total_rows = 0

    try:

        with gzip.open(
            temporary_path,
            mode="wt",
            encoding="utf-8",
            newline="",
            compresslevel=5,
        ) as handle:

            for chunk in pd.read_csv(
                score_path,
                compression="infer",
                usecols=input_columns,
                chunksize=chunksize,
                low_memory=False,
            ):

                probabilities = pd.to_numeric(
                    chunk["predicted_default_probability"],
                    errors="coerce",
                )

                if probabilities.isna().any():
                    raise RuntimeError(
                        "Missing probability found in scored data."
                    )

                chunk["risk_band"] = assign_risk_band(
                    probabilities.to_numpy(),
                    lower_threshold,
                    upper_threshold,
                )

                chunk["cohort_split"] = cohort_labels(
                    chunk["issue_d"],
                    boundaries,
                )

                chunk.to_csv(
                    handle,
                    index=False,
                    header=(total_rows == 0),
                )

                total_rows += len(chunk)

                update_aggregates(
                    chunk,
                    ["risk_band"],
                    grouped_accumulators["portfolio_by_risk_band"],
                )

                update_aggregates(
                    chunk,
                    ["grade", "risk_band"],
                    grouped_accumulators["by_grade"],
                )

                update_aggregates(
                    chunk,
                    ["purpose", "risk_band"],
                    grouped_accumulators["by_purpose"],
                )

                update_aggregates(
                    chunk,
                    ["addr_state", "risk_band"],
                    grouped_accumulators["by_geography"],
                )

                update_aggregates(
                    chunk,
                    ["cohort_split", "risk_band"],
                    grouped_accumulators["by_cohort_and_band"],
                )

                if total_rows % (chunksize * 5) == 0:
                    print(
                        f"Processed {total_rows:,} portfolio records...",
                        flush=True,
                    )

        if total_rows != int(scoring_metadata["rows_scored"]):
            raise RuntimeError(
                f"Portfolio row reconciliation failed: "
                f"{total_rows} != {scoring_metadata['rows_scored']}"
            )

        os.replace(
            temporary_path,
            output_path,
        )

    finally:
        temporary_path.unlink(missing_ok=True)

    print("\n[4/5] Writing portfolio intelligence tables...")

    table_specs = {
        "portfolio_risk_summary.csv": (
            "portfolio_by_risk_band",
            ["risk_band"],
        ),
        "risk_distribution_by_grade.csv": (
            "by_grade",
            ["grade", "risk_band"],
        ),
        "risk_distribution_by_purpose.csv": (
            "by_purpose",
            ["purpose", "risk_band"],
        ),
        "risk_distribution_by_geography.csv": (
            "by_geography",
            ["addr_state", "risk_band"],
        ),
        "predicted_vs_historical_outcomes.csv": (
            "by_cohort_and_band",
            ["cohort_split", "risk_band"],
        ),
    }

    generated_tables = {}

    for filename, (accumulator_name, keys) in table_specs.items():

        table = create_aggregate_table(
            grouped_accumulators[accumulator_name],
            keys,
            total_rows,
        )

        destination = analytics_dir / filename

        table.to_csv(
            destination,
            index=False,
        )

        generated_tables[filename] = table

        print(
            f"Created {filename}: {len(table):,} rows"
        )

    # Portfolio funded-principal exposure by band.
    risk_summary = generated_tables[
        "portfolio_risk_summary.csv"
    ]

    risk_summary["risk_band"] = pd.Categorical(
        risk_summary["risk_band"],
        categories=RISK_ORDER,
        ordered=True,
    )

    risk_summary = risk_summary.sort_values(
        "risk_band"
    ).reset_index(drop=True)

    risk_summary.to_csv(
        analytics_dir / "portfolio_risk_summary.csv",
        index=False,
    )

    # Predicted versus observed historical outcomes.
    comparison = generated_tables[
        "predicted_vs_historical_outcomes.csv"
    ]

    comparison["predicted_minus_observed_default_rate_pp"] = (
        comparison["mean_predicted_default_probability_pct"]
        - comparison["observed_default_rate_pct"]
    )

    comparison.to_csv(
        analytics_dir / "predicted_vs_historical_outcomes.csv",
        index=False,
    )

    # Independent test validation.
    validation_result = validate_test_ordering(
        comparison
    )

    threshold_result["independent_test_validation"] = (
        validation_result
    )

    threshold_result["risk_band_status"] = (
        "validated_on_independent_test"
        if validation_result["passed"]
        else "test_ordering_or_support_not_confirmed"
    )

    threshold_result["score_assignment_rule"] = (
        "Low when probability <= lower threshold; "
        "Medium when lower threshold < probability <= upper threshold; "
        "High when probability > upper threshold."
    )

    threshold_result["thresholds_use_test_data"] = False

    threshold_path = (
        report_dir / "phase6_risk_band_thresholds.json"
    )

    threshold_path.write_text(
        json.dumps(
            threshold_result,
            indent=2,
            allow_nan=False,
        ),
        encoding="utf-8",
    )

    portfolio_metadata = {
        "phase": 6,
        "status": "portfolio_intelligence_completed",
        "scoring_run_id": scoring_metadata["scoring_run_id"],
        "model_version": scoring_metadata["model_version"],
        "model_artifact_sha256": scoring_metadata[
            "model_artifact_sha256"
        ],
        "source_score_rows": total_rows,
        "segmented_output": str(
            output_path.relative_to(root)
        ).replace("\\", "/"),
        "rows_reconciled": (
            total_rows == int(scoring_metadata["rows_scored"])
        ),
        "risk_band_thresholds": {
            "lower": lower_threshold,
            "upper": upper_threshold,
        },
        "risk_band_validation_status": threshold_result[
            "risk_band_status"
        ],
        "risk_band_test_validation": validation_result,
        "validation_default_rates": dict(
            zip(
                RISK_ORDER,
                threshold_result[
                    "validation_observed_default_rates"
                ],
            )
        ),
        "independent_test_default_rates": dict(
            zip(
                RISK_ORDER,
                validation_result.get(
                    "observed_test_default_rates",
                    [],
                )
            )
        ) if validation_result.get(
            "observed_test_default_rates"
        ) else {},
        "exposure_definition": (
            "Original funded principal from funded_amnt. "
            "Probability-weighted funded principal equals funded amount "
            "multiplied by estimated historical default-outcome probability. "
            "This is not EAD, expected credit loss or current outstanding balance."
        ),
        "geography_policy": (
            "addr_state used only for aggregate portfolio reporting, "
            "not as a model predictor."
        ),
        "unresolved_outcomes": (
            "Scored but excluded from observed historical default-rate denominators."
        ),
        "source_dataset_modified": False,
        "generated_tables": list(table_specs),
    }

    summary_path = (
        report_dir / "phase6_portfolio_intelligence.json"
    )

    summary_path.write_text(
        json.dumps(
            portfolio_metadata,
            indent=2,
            allow_nan=False,
        ),
        encoding="utf-8",
    )

    # Human-readable report.
    report = [
        "# LendScope 360 — Phase 6 Portfolio Intelligence",
        "",
        "## Scoring population",
        "",
        f"- Loan records: {total_rows:,}",
        f"- Model version: {scoring_metadata['model_version']}",
        f"- Scoring run ID: {scoring_metadata['scoring_run_id']}",
        "",
        "## Risk segmentation",
        "",
        f"- Low/Medium cutoff: {lower_threshold:.8f}",
        f"- Medium/High cutoff: {upper_threshold:.8f}",
        f"- Threshold derivation: {threshold_result['method']}",
        f"- Independent test status: {threshold_result['risk_band_status']}",
        "",
        "### Validation observed default rates",
        "",
        "| Risk band | Observed default rate |",
        "|---|---:|",
    ]

    for band, rate in zip(
        RISK_ORDER,
        threshold_result["validation_observed_default_rates"],
    ):
        report.append(f"| {band} | {rate:.3%} |")

    report.extend([
        "",
        "## Independent test validation",
        "",
        validation_result["reason"],
        "",
        "## Portfolio exposure",
        "",
        "Original funded principal is used as the exposure measure. "
        "Probability-weighted funded principal is a modelled analytical "
        "measure, not EAD or expected credit loss.",
        "",
        "## Portfolio dimensions",
        "",
        "- Risk distribution by loan grade",
        "- Risk distribution by loan purpose",
        "- Risk distribution by geography",
        "- Predicted versus historical outcomes by cohort and risk band",
        "",
        "## Outcome treatment",
        "",
        "Unresolved loans are scored but excluded from historical default-rate "
        "denominators. Actual observed outcomes are preserved separately "
        "from predicted probabilities.",
        "",
        "## Generated data products",
        "",
    ])

    for filename in table_specs:
        report.append(f"- `data/analytics/phase6/{filename}`")

    report.extend([
        "",
        "- `data/analytics/phase6/portfolio_risk_summary.csv`",
        "- `data/processed/phase6/loan_level_risk_scores_segmented.csv.gz`",
        "- `reports/phase6/phase6_risk_band_thresholds.json`",
        "",
        "## Limitations",
        "",
        "This is a historical resolved-loan outcome probability estimate, "
        "not a fixed-horizon regulatory PD. Risk band thresholds are "
        "derived from the validation cohort and independently assessed "
        "on the later test cohort. A failed test ordering check must be "
        "treated as unvalidated, not silently overridden.",
    ])

    (report_dir / "phase6_portfolio_intelligence_report.md").write_text(
        "\n".join(report),
        encoding="utf-8",
    )

    result = {
        **portfolio_metadata,
        "risk_band_validation": threshold_result,
    }

    print("\n[5/5] Portfolio intelligence completed.")

    print("Rows segmented:", f"{total_rows:,}")
    print("Risk band status:", threshold_result["risk_band_status"])
    print("Segmented output:", output_path)
    print("Threshold report:", threshold_path)

    return result


# ------------------------------------------------------------
# 8. COMMAND LINE INTERFACE
# ------------------------------------------------------------

def main() -> None:

    parser = argparse.ArgumentParser(
        description="LendScope 360 Phase 6 portfolio intelligence."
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

    result = run_portfolio_intelligence(
        args.root,
        args.chunksize,
    )

    print("\nFinal Phase 6 portfolio summary:")

    print(
        json.dumps(
            result,
            indent=2,
            default=str,
        )
    )


if __name__ == "__main__":
    main()
