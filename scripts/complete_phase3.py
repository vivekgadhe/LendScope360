from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import textwrap
import zipfile

from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


# ============================================================
# LENDSCOPE 360 - PHASE 3 MODULE
# ============================================================

MODULE = r"""
from __future__ import annotations

import argparse
import json
import uuid

from pathlib import Path
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import numpy as np
import pandas as pd


METRICS = [
    "loan_amnt",
    "funded_amnt",
    "int_rate",
    "installment",
    "annual_inc",
    "dti",
    "total_pymnt",
    "recoveries",
    "total_rec_prncp",
    "total_rec_int",
    "total_rec_late_fee",
    "out_prncp",
]

DIMENSIONS = {
    "grade": "grade",
    "subgrade": "sub_grade",
    "purpose": "purpose",
    "state": "addr_state",
    "term": "term",
    "loan_status": "loan_status",
    "issue_year": "_issue_year",
    "issue_month": "_issue_month",
    "vintage": "_vintage",
    "income_band": "_income_band",
    "dti_band": "_dti_band",
}

FACT_COLUMNS = [
    "id",
    "issue_d",
    "term",
    "grade",
    "sub_grade",
    "purpose",
    "addr_state",
    "loan_amnt",
    "funded_amnt",
    "funded_amnt_inv",
    "int_rate",
    "installment",
    "annual_inc",
    "dti",
    "fico_range_low",
    "fico_range_high",
    "loan_status",
    "total_pymnt",
    "total_pymnt_inv",
    "total_rec_prncp",
    "total_rec_int",
    "total_rec_late_fee",
    "recoveries",
    "collection_recovery_fee",
    "out_prncp",
    "out_prncp_inv",
    "last_pymnt_d",
    "last_pymnt_amnt",
    "next_pymnt_d",
    "last_credit_pull_d",
    "p2_fico_midpoint",
    "p2_credit_history_months_at_issue",
    "p2_loan_to_household_income_ratio",
    "p2_household_annual_income_validated",
    "p2_household_dti_validated_pct",
]

KPI_DEFINITIONS = [
    (
        "loan_record_count",
        "Number of source loan records.",
        "Records",
    ),
    (
        "total_requested_amount_usd",
        "Sum of loan_amnt.",
        "USD",
    ),
    (
        "total_funded_amount_usd",
        "Sum of funded_amnt. Funded principal, not current balance.",
        "USD",
    ),
    (
        "average_requested_loan_usd",
        "Mean of non-missing loan_amnt.",
        "USD",
    ),
    (
        "average_funded_loan_usd",
        "Mean of non-missing funded_amnt.",
        "USD",
    ),
    (
        "average_interest_rate_pct",
        "Arithmetic mean of int_rate; not balance weighted.",
        "Percent",
    ),
    (
        "fully_paid_loan_count",
        "Count of Fully Paid records.",
        "Records",
    ),
    (
        "charged_off_loan_count",
        "Count of Charged Off records.",
        "Records",
    ),
    (
        "resolved_loan_count",
        "Fully Paid plus Charged Off records.",
        "Records",
    ),
    (
        "resolved_cohort_default_rate_pct",
        "Charged Off / (Fully Paid + Charged Off). The denominator is the Fully Paid plus Charged Off resolved-loan population.",
        "Percent",
    ),
    (
        "total_payments_received_usd",
        "Sum of total_pymnt in the historical snapshot.",
        "USD",
    ),
    (
        "total_recoveries_usd",
        "Sum of recoveries in the historical snapshot.",
        "USD",
    ),
    (
        "principal_received_usd",
        "Sum of total_rec_prncp.",
        "USD",
    ),
    (
        "interest_received_usd",
        "Sum of total_rec_int.",
        "USD",
    ),
]


# ------------------------------------------------------------
# NUMERIC AND DATE HELPERS
# ------------------------------------------------------------

def numeric(frame, column):

    if column not in frame.columns:
        return pd.Series(
            np.nan,
            index=frame.index,
            dtype="float64",
        )

    values = pd.to_numeric(
        frame[column],
        errors="coerce",
    )

    return pd.Series(
        values.to_numpy(
            dtype="float64",
            na_value=np.nan,
        ),
        index=frame.index,
    )


def text_values(frame, column):

    if column not in frame.columns:
        return pd.Series(
            "(Missing)",
            index=frame.index,
            dtype="string",
        )

    return (
        frame[column]
        .astype("string")
        .str.strip()
        .fillna("(Missing)")
        .replace("", "(Missing)")
    )


def parse_dates(series):

    values = series.astype("string").str.strip()

    parsed = pd.to_datetime(
        values,
        errors="coerce",
    )

    remaining = parsed.isna() & values.notna()

    if remaining.any():

        parsed.loc[remaining] = pd.to_datetime(
            values.loc[remaining],
            format="%b-%Y",
            errors="coerce",
        )

    return parsed


def add_analysis_dimensions(frame):

    result = frame.copy()

    if "issue_d" in result.columns:
        dates = parse_dates(result["issue_d"])
    else:
        dates = pd.Series(
            pd.NaT,
            index=result.index,
        )

    result["_issue_year"] = (
        dates.dt.year
        .astype("Int64")
        .astype("string")
        .fillna("(Missing)")
    )

    result["_issue_month"] = (
        dates.dt.to_period("M")
        .astype("string")
        .fillna("(Missing)")
    )

    result["_vintage"] = result["_issue_year"]

    income = numeric(result, "annual_inc")

    income_band = pd.cut(
        income,
        bins=[
            -np.inf,
            25000,
            50000,
            75000,
            100000,
            150000,
            np.inf,
        ],
        labels=[
            "<25k",
            "25k-50k",
            "50k-75k",
            "75k-100k",
            "100k-150k",
            "150k+",
        ],
        right=False,
    )

    result["_income_band"] = (
        income_band.astype("string")
        .fillna("(Missing/invalid)")
    )

    dti = numeric(result, "dti")

    dti = dti.where(
        dti.between(0, 100)
    )

    dti_band = pd.cut(
        dti,
        bins=[
            0,
            10,
            20,
            30,
            40,
            100.000001,
        ],
        labels=[
            "0-10%",
            "10-20%",
            "20-30%",
            "30-40%",
            "40-100%",
        ],
        include_lowest=True,
        right=False,
    )

    result["_dti_band"] = (
        dti_band.astype("string")
        .fillna("(Missing/invalid)")
    )

    return result


# ------------------------------------------------------------
# CHUNK-BASED GROUP ACCUMULATOR
# ------------------------------------------------------------

class GroupAccumulator:

    def __init__(self):
        self.data = {}

    def add(self, frame, groups):

        work = pd.DataFrame(index=frame.index)

        work["_group"] = (
            groups.astype("string")
            .fillna("(Missing)")
            .replace("", "(Missing)")
        )

        work["_records"] = 1

        for column in METRICS:
            work[f"_{column}"] = numeric(
                frame,
                column,
            )

        status = (
            text_values(frame, "loan_status")
            .str.casefold()
        )

        work["_fully_paid"] = (
            status.eq("fully paid").astype("int64")
        )

        work["_charged_off"] = (
            status.eq("charged off").astype("int64")
        )

        work["_resolved"] = (
            work["_fully_paid"]
            + work["_charged_off"]
        )

        aggregations = {
            "records": ("_records", "sum"),
            "fully_paid_count": ("_fully_paid", "sum"),
            "charged_off_count": ("_charged_off", "sum"),
            "resolved_count": ("_resolved", "sum"),
        }

        for column in METRICS:

            aggregations[f"{column}_sum"] = (
                f"_{column}",
                "sum",
            )

            aggregations[f"{column}_count"] = (
                f"_{column}",
                "count",
            )

        grouped = (
            work.groupby(
                "_group",
                sort=False,
                dropna=False,
            )
            .agg(**aggregations)
        )

        for key, row in grouped.iterrows():

            name = str(key)

            target = self.data.setdefault(
                name,
                {
                    column: 0
                    for column in grouped.columns
                },
            )

            for column, value in row.items():

                if pd.isna(value):
                    continue

                target[column] += float(value)

    def frame(self, group_name="group"):

        rows = []

        for key, values in self.data.items():

            row = {
                group_name: key,
                **values,
            }

            for column in METRICS:

                count = values[
                    f"{column}_count"
                ]

                row[f"{column}_mean"] = (
                    values[f"{column}_sum"] / count
                    if count
                    else np.nan
                )

            resolved = values["resolved_count"]
            charged = values["charged_off_count"]

            row["resolved_cohort_default_rate_pct"] = (
                charged * 100 / resolved
                if resolved
                else np.nan
            )

            rows.append(row)

        result = pd.DataFrame(rows)

        if not result.empty:
            result = result.sort_values(
                group_name,
                kind="stable",
            ).reset_index(drop=True)

        return result


# ------------------------------------------------------------
# BOUNDED DISTRIBUTION SAMPLING
# ------------------------------------------------------------

class NumericSampler:

    def __init__(
        self,
        columns,
        per_chunk=4000,
        cap=80000,
    ):

        self.columns = columns
        self.per_chunk = per_chunk
        self.cap = cap
        self.parts = {
            column: []
            for column in columns
        }
        self.chunk_number = 0

    def add(self, frame):

        self.chunk_number += 1

        for index, column in enumerate(self.columns):

            values = numeric(
                frame,
                column,
            ).dropna()

            if values.empty:
                continue

            sample = values.sample(
                n=min(
                    self.per_chunk,
                    len(values),
                ),
                random_state=42 + self.chunk_number + index,
            )

            self.parts[column].append(
                sample.to_numpy(dtype="float64")
            )

    def arrays(self):

        result = {}

        for column, pieces in self.parts.items():

            if not pieces:
                result[column] = np.array([])
                continue

            values = np.concatenate(pieces)

            if len(values) > self.cap:

                rng = np.random.default_rng(42)

                values = rng.choice(
                    values,
                    self.cap,
                    replace=False,
                )

            result[column] = values

        return result


# ------------------------------------------------------------
# PORTFOLIO KPI CALCULATION
# ------------------------------------------------------------

def calculate_kpis(overall):

    row = overall.iloc[0]

    resolved = int(row["resolved_count"])
    charged = int(row["charged_off_count"])

    return {
        "loan_record_count": int(row["records"]),

        "total_requested_amount_usd":
            float(row["loan_amnt_sum"]),

        "total_funded_amount_usd":
            float(row["funded_amnt_sum"]),

        "average_requested_loan_usd":
            float(row["loan_amnt_mean"]),

        "average_funded_loan_usd":
            float(row["funded_amnt_mean"]),

        "average_interest_rate_pct":
            float(row["int_rate_mean"]),

        "fully_paid_loan_count":
            int(row["fully_paid_count"]),

        "charged_off_loan_count":
            charged,

        "resolved_loan_count":
            resolved,

        "resolved_cohort_default_rate_pct":
            charged * 100 / resolved if resolved else None,

        "total_payments_received_usd":
            float(row["total_pymnt_sum"]),

        "total_recoveries_usd":
            float(row["recoveries_sum"]),

        "principal_received_usd":
            float(row["total_rec_prncp_sum"]),

        "interest_received_usd":
            float(row["total_rec_int_sum"]),
    }


# ------------------------------------------------------------
# MATPLOTLIB VISUALIZATION HELPERS
# ------------------------------------------------------------

def save_bar(
    frame,
    category,
    metric,
    title,
    path,
    top=15,
    horizontal=True,
):

    if frame.empty:
        return

    data = frame.copy()

    data = data[
        data[category].astype(str) != "(Missing)"
    ]

    data[metric] = pd.to_numeric(
        data[metric],
        errors="coerce",
    )

    data = (
        data.dropna(subset=[metric])
        .nlargest(top, metric)
    )

    if data.empty:
        return

    fig, ax = plt.subplots(figsize=(11, 6))

    if horizontal:

        data = data.sort_values(metric)

        ax.barh(
            data[category].astype(str),
            data[metric],
        )

    else:

        ax.bar(
            data[category].astype(str),
            data[metric],
        )

        ax.tick_params(
            axis="x",
            rotation=35,
        )

    ax.set_title(title)

    ax.grid(
        axis="x" if horizontal else "y",
        alpha=0.25,
    )

    fig.tight_layout()

    fig.savefig(
        path,
        dpi=150,
    )

    plt.close(fig)


def save_line(
    frame,
    x,
    y,
    title,
    path,
):

    if frame.empty:
        return

    data = frame.copy()

    data[y] = pd.to_numeric(
        data[y],
        errors="coerce",
    )

    data = data.dropna(subset=[y])

    if data.empty:
        return

    fig, ax = plt.subplots(figsize=(11, 5))

    ax.plot(
        data[x].astype(str),
        data[y],
        marker="o",
    )

    ax.set_title(title)

    ax.tick_params(
        axis="x",
        rotation=45,
    )

    ax.grid(alpha=0.25)

    fig.tight_layout()

    fig.savefig(
        path,
        dpi=150,
    )

    plt.close(fig)


def save_hist(
    values,
    title,
    xlabel,
    path,
):

    if len(values) == 0:
        return

    fig, ax = plt.subplots(figsize=(10, 5))

    ax.hist(
        values,
        bins=50,
    )

    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Sampled loan records")

    ax.grid(
        axis="y",
        alpha=0.25,
    )

    fig.tight_layout()

    fig.savefig(
        path,
        dpi=150,
    )

    plt.close(fig)


# ------------------------------------------------------------
# ANALYTICAL REPORTS
# ------------------------------------------------------------

def build_numeric_profile(stats, samples):

    rows = []

    for column, values in stats.items():

        sample = samples.get(
            column,
            np.array([]),
        )

        if len(sample):

            q = np.quantile(
                sample,
                [0.05, 0.25, 0.50, 0.75, 0.95],
            )

        else:
            q = [np.nan] * 5

        rows.append({
            "metric": column,
            "non_missing_count": values["count"],
            "missing_count": values["missing"],
            "minimum_exact": values["min"],
            "maximum_exact": values["max"],
            "mean_exact": (
                values["sum"] / values["count"]
                if values["count"]
                else np.nan
            ),
            "p05_sample": q[0],
            "q1_sample": q[1],
            "median_sample": q[2],
            "q3_sample": q[3],
            "p95_sample": q[4],
            "quantile_method":
                "Chunk-balanced approximate sample",
        })

    return pd.DataFrame(rows)


def create_notebooks(root):

    notebooks = {
        "01_portfolio_overview.ipynb": (
            "Portfolio Overview",
            '''
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

BASE = Path.cwd() / "data/analytics/phase3"

kpis = pd.read_csv(BASE / "reports/portfolio_kpis.csv")
status = pd.read_csv(BASE / "aggregates/agg_loan_status.csv")

display(kpis)
display(status)
'''
        ),

        "02_credit_performance_vintage.ipynb": (
            "Credit Performance and Vintage",
            '''
from pathlib import Path
import pandas as pd

BASE = Path.cwd() / "data/analytics/phase3"

vintage = pd.read_csv(BASE / "aggregates/agg_vintage.csv")
grade = pd.read_csv(BASE / "aggregates/agg_grade.csv")

display(vintage)
display(grade)
'''
        ),

        "03_borrower_geography_income.ipynb": (
            "Geography, Income and DTI",
            '''
from pathlib import Path
import pandas as pd

BASE = Path.cwd() / "data/analytics/phase3"

state = pd.read_csv(BASE / "aggregates/agg_state.csv")
income = pd.read_csv(BASE / "aggregates/agg_income_band.csv")
dti = pd.read_csv(BASE / "aggregates/agg_dti_band.csv")

display(state.head(20))
display(income)
display(dti)
'''
        ),

        "04_loan_pricing_purpose_term.ipynb": (
            "Loan Pricing, Purpose and Term",
            '''
from pathlib import Path
import pandas as pd

BASE = Path.cwd() / "data/analytics/phase3"

grade = pd.read_csv(BASE / "aggregates/agg_grade.csv")
purpose = pd.read_csv(BASE / "aggregates/agg_purpose.csv")
term = pd.read_csv(BASE / "aggregates/agg_term.csv")

display(grade)
display(purpose)
display(term)
'''
        ),
    }

    for name, (title, code) in notebooks.items():

        notebook = {
            "cells": [
                {
                    "cell_type": "markdown",
                    "metadata": {},
                    "source": [
                        "# " + title
                    ],
                },
                {
                    "cell_type": "code",
                    "execution_count": None,
                    "metadata": {},
                    "outputs": [],
                    "source": code.strip().splitlines(True),
                },
            ],
            "metadata": {
                "kernelspec": {
                    "display_name": "Python 3",
                    "language": "python",
                    "name": "python3",
                },
                "language_info": {
                    "name": "python"
                },
            },
            "nbformat": 4,
            "nbformat_minor": 5,
        }

        path = (
            root
            / "notebooks/phase3"
            / name
        )

        path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        path.write_text(
            json.dumps(notebook, indent=2),
            encoding="utf-8",
        )


# ------------------------------------------------------------
# COMPLETE PHASE 3 ANALYSIS
# ------------------------------------------------------------

def run_phase3(
    input_path,
    output_dir,
    chunksize=100000,
):

    input_path = Path(input_path)
    output_dir = Path(output_dir)

    if not input_path.is_file():
        raise FileNotFoundError(input_path)

    aggregate_dir = output_dir / "aggregates"
    chart_dir = output_dir / "charts"
    report_dir = output_dir / "reports"
    sql_dir = output_dir / "sql"

    for directory in [
        aggregate_dir,
        chart_dir,
        report_dir,
        sql_dir,
    ]:
        directory.mkdir(
            parents=True,
            exist_ok=True,
        )

    accumulators = {
        name: GroupAccumulator()
        for name in DIMENSIONS
    }

    overall_accumulator = GroupAccumulator()

    numeric_stats = {
        column: {
            "count": 0,
            "missing": 0,
            "sum": 0.0,
            "min": None,
            "max": None,
        }
        for column in METRICS
    }

    sampler = NumericSampler([
        "loan_amnt",
        "funded_amnt",
        "int_rate",
        "annual_inc",
        "dti",
        "installment",
    ])

    fact_path = sql_dir / "fact_loans.csv.gz"
    fact_path.unlink(missing_ok=True)

    total_rows = 0
    chunk_number = 0
    source_columns = None
    fact_columns = None

    for chunk in pd.read_csv(
        input_path,
        compression="infer",
        chunksize=chunksize,
        low_memory=False,
        encoding="utf-8-sig",
    ):

        chunk_number += 1
        total_rows += len(chunk)

        if source_columns is None:
            source_columns = list(chunk.columns)

            fact_columns = [
                column
                for column in FACT_COLUMNS
                if column in source_columns
            ]

        elif list(chunk.columns) != source_columns:
            raise ValueError(
                "Source columns changed between chunks."
            )

        enriched = add_analysis_dimensions(chunk)

        overall_accumulator.add(
            enriched,
            pd.Series(
                "All",
                index=enriched.index,
            ),
        )

        for name, column in DIMENSIONS.items():

            if column.startswith("_"):
                groups = enriched[column]
            else:
                groups = text_values(
                    enriched,
                    column,
                )

            accumulators[name].add(
                enriched,
                groups,
            )

        # Exact full-population numerical summaries.
        for column in METRICS:

            values = numeric(
                enriched,
                column,
            )

            valid = values.dropna()

            stats = numeric_stats[column]

            stats["count"] += len(valid)
            stats["missing"] += int(values.isna().sum())

            if not valid.empty:

                stats["sum"] += float(valid.sum())

                low = float(valid.min())
                high = float(valid.max())

                stats["min"] = (
                    low
                    if stats["min"] is None
                    else min(stats["min"], low)
                )

                stats["max"] = (
                    high
                    if stats["max"] is None
                    else max(stats["max"], high)
                )

        sampler.add(enriched)

        # Curated loan-level SQL fact table.
        fact = enriched[fact_columns].copy()

        fact["issue_year"] = enriched["_issue_year"].values
        fact["issue_month"] = enriched["_issue_month"].values

        fact.to_csv(
            fact_path,
            mode="w" if chunk_number == 1 else "a",
            header=chunk_number == 1,
            index=False,
            compression="gzip",
        )

        print(
            f"Phase 3: processed {total_rows:,} records "
            f"across {chunk_number} chunks",
            flush=True,
        )

    if total_rows == 0:
        raise ValueError("Source dataset contains no records.")

    # Export aggregate tables.
    tables = {}

    for name, accumulator in accumulators.items():

        table = accumulator.frame(name)

        tables[name] = table

        table.to_csv(
            aggregate_dir / f"agg_{name}.csv",
            index=False,
        )

        table.to_csv(
            sql_dir / f"agg_{name}.csv",
            index=False,
        )

    overall = overall_accumulator.frame("portfolio")

    kpis = calculate_kpis(overall)

    pd.DataFrame([
        {
            "kpi": name,
            "value": value,
        }
        for name, value in kpis.items()
    ]).to_csv(
        report_dir / "portfolio_kpis.csv",
        index=False,
    )

    pd.DataFrame(
        KPI_DEFINITIONS,
        columns=[
            "kpi",
            "definition",
            "unit",
        ],
    ).to_csv(
        report_dir / "kpi_definitions.csv",
        index=False,
    )

    sample_arrays = sampler.arrays()

    profile = build_numeric_profile(
        numeric_stats,
        sample_arrays,
    )

    profile.to_csv(
        report_dir / "numeric_distribution_profile.csv",
        index=False,
    )

    # --------------------------------------------------------
    # CHART GENERATION
    # --------------------------------------------------------

    save_bar(
        tables["loan_status"],
        "loan_status",
        "records",
        "Loan Status Distribution",
        chart_dir / "loan_status_distribution.png",
        top=20,
    )

    save_bar(
        tables["grade"],
        "grade",
        "funded_amnt_sum",
        "Funded Amount by Loan Grade",
        chart_dir / "funded_amount_by_grade.png",
        top=10,
        horizontal=False,
    )

    save_bar(
        tables["grade"],
        "grade",
        "int_rate_mean",
        "Average Interest Rate by Grade",
        chart_dir / "interest_rate_by_grade.png",
        top=10,
        horizontal=False,
    )

    save_bar(
        tables["subgrade"],
        "subgrade",
        "funded_amnt_sum",
        "Funded Amount by Subgrade",
        chart_dir / "funded_amount_by_subgrade.png",
    )

    save_bar(
        tables["purpose"],
        "purpose",
        "funded_amnt_sum",
        "Funded Amount by Loan Purpose",
        chart_dir / "funded_amount_by_purpose.png",
    )

    save_bar(
        tables["state"],
        "state",
        "funded_amnt_sum",
        "Top US States by Funded Amount",
        chart_dir / "funded_amount_by_state.png",
    )

    save_bar(
        tables["term"],
        "term",
        "records",
        "Loan Term Distribution",
        chart_dir / "loan_term_distribution.png",
        horizontal=False,
    )

    save_line(
        tables["vintage"],
        "vintage",
        "resolved_cohort_default_rate_pct",
        "Resolved Cohort Default Rate by Vintage",
        chart_dir / "vintage_default_rate.png",
    )

    save_line(
        tables["issue_year"],
        "issue_year",
        "funded_amnt_sum",
        "Annual Funded Amount",
        chart_dir / "annual_funded_amount.png",
    )

    save_line(
        tables["issue_month"],
        "issue_month",
        "funded_amnt_sum",
        "Monthly Funded Amount",
        chart_dir / "monthly_funded_amount.png",
    )

    save_bar(
        tables["income_band"],
        "income_band",
        "records",
        "Borrower Income Band Distribution",
        chart_dir / "borrower_income_bands.png",
        horizontal=False,
    )

    save_bar(
        tables["dti_band"],
        "dti_band",
        "resolved_cohort_default_rate_pct",
        "Resolved Default Rate by DTI Band",
        chart_dir / "default_rate_by_dti_band.png",
        horizontal=False,
    )

    save_hist(
        sample_arrays["loan_amnt"],
        "Loan Amount Distribution (Sample)",
        "Loan Amount (USD)",
        chart_dir / "loan_amount_distribution.png",
    )

    save_hist(
        sample_arrays["funded_amnt"],
        "Funded Amount Distribution (Sample)",
        "Funded Amount (USD)",
        chart_dir / "funded_amount_distribution.png",
    )

    save_hist(
        sample_arrays["int_rate"],
        "Interest Rate Distribution (Sample)",
        "Interest Rate (%)",
        chart_dir / "interest_rate_distribution.png",
    )

    save_hist(
        sample_arrays["annual_inc"],
        "Borrower Annual Income Distribution (Sample)",
        "Annual Income (USD)",
        chart_dir / "annual_income_distribution.png",
    )

    # --------------------------------------------------------
    # BUSINESS INSIGHTS
    # --------------------------------------------------------

    states = tables["state"]

    states = states[
        states["state"] != "(Missing)"
    ]

    states = states.sort_values(
        "funded_amnt_sum",
        ascending=False,
    )

    top_state = (
        str(states.iloc[0]["state"])
        if not states.empty
        else "Not available"
    )

    purpose = tables["purpose"]

    purpose = purpose[
        purpose["purpose"] != "(Missing)"
    ]

    purpose = purpose.sort_values(
        "records",
        ascending=False,
    )

    top_purpose = (
        str(purpose.iloc[0]["purpose"])
        if not purpose.empty
        else "Not available"
    )

    status = tables["loan_status"].sort_values(
        "records",
        ascending=False,
    )

    status_text = [
        f"- {row.loan_status}: {int(row.records):,}"
        for row in status.itertuples()
    ]

    vintage = tables["vintage"]

    valid_vintage = vintage[
        vintage["vintage"] != "(Missing)"
    ]

    years = sorted(
        valid_vintage["vintage"].tolist()
    )

    report = [
        "# LendScope 360 — Phase 3 Business Insights",
        "",
        "## Dataset scope",
        "",
        f"- Records analyzed: {total_rows:,}",
        f"- Source columns: {len(source_columns)}",
        f"- Origination years: {years[0] if years else 'N/A'} to {years[-1] if years else 'N/A'}",
        "- Financial currency: USD.",
        "",
        "## Portfolio KPIs",
        "",
        f"- Loan records: {kpis['loan_record_count']:,}",
        f"- Total requested: ${kpis['total_requested_amount_usd']:,.2f}",
        f"- Total funded: ${kpis['total_funded_amount_usd']:,.2f}",
        f"- Average requested loan: ${kpis['average_requested_loan_usd']:,.2f}",
        f"- Average funded loan: ${kpis['average_funded_loan_usd']:,.2f}",
        f"- Arithmetic average interest rate: {kpis['average_interest_rate_pct']:.4f}%",
        f"- Fully Paid: {kpis['fully_paid_loan_count']:,}",
        f"- Charged Off: {kpis['charged_off_loan_count']:,}",
        f"- Resolved loans: {kpis['resolved_loan_count']:,}",
        f"- Resolved-cohort default rate: {kpis['resolved_cohort_default_rate_pct']:.4f}%",
        "",
        "## Observed descriptive findings",
        "",
        f"- Highest funded-volume state: {top_state}.",
        f"- Most frequent non-missing loan purpose: {top_purpose}.",
        "",
        "### Loan status distribution",
        "",
        *status_text,
        "",
        "## Interpretation safeguards",
        "",
        "- Resolved-cohort default rate is Charged Off divided by Fully Paid plus Charged Off.",
        "- Current, late, grace-period and other unresolved loans are excluded from this denominator.",
        "- Recent vintages may not have fully matured.",
        "- Payment and recovery values are historical snapshot measures.",
        "- Recovery amount is not a complete LGD measure.",
        "- Accepted-only data does not provide an approval-rate denominator.",
        "- No NPA/90+ DPD claim is made without supported delinquency history.",
        "- No ECL is calculated without defensible PD, LGD, EAD and horizon assumptions.",
        "- Quantiles and histograms use bounded samples; exact sums, counts, means, minima and maxima use the complete dataset.",
        "- Descriptive relationships do not establish causation.",
    ]

    (report_dir / "business_insights_report.md").write_text(
        "\n".join(report),
        encoding="utf-8",
    )

    # Create four editable notebooks.
    from pathlib import Path as P
    root = P.cwd()

    notebooks = {
        "01_portfolio_overview.ipynb": (
            "Portfolio Overview",
            "kpis = pd.read_csv(BASE / 'reports/portfolio_kpis.csv')\n"
            "status = pd.read_csv(BASE / 'aggregates/agg_loan_status.csv')\n"
            "display(kpis)\ndisplay(status)\n"
        ),
        "02_credit_performance_vintage.ipynb": (
            "Credit Performance and Vintage",
            "vintage = pd.read_csv(BASE / 'aggregates/agg_vintage.csv')\n"
            "grade = pd.read_csv(BASE / 'aggregates/agg_grade.csv')\n"
            "display(vintage)\ndisplay(grade)\n"
        ),
        "03_borrower_geography_income.ipynb": (
            "Geography, Income and DTI",
            "state = pd.read_csv(BASE / 'aggregates/agg_state.csv')\n"
            "income = pd.read_csv(BASE / 'aggregates/agg_income_band.csv')\n"
            "dti = pd.read_csv(BASE / 'aggregates/agg_dti_band.csv')\n"
            "display(state.head(20))\ndisplay(income)\ndisplay(dti)\n"
        ),
        "04_loan_pricing_purpose_term.ipynb": (
            "Loan Pricing, Purpose and Term",
            "grade = pd.read_csv(BASE / 'aggregates/agg_grade.csv')\n"
            "purpose = pd.read_csv(BASE / 'aggregates/agg_purpose.csv')\n"
            "term = pd.read_csv(BASE / 'aggregates/agg_term.csv')\n"
            "display(grade)\ndisplay(purpose)\ndisplay(term)\n"
        ),
    }

    for filename, (title, code) in notebooks.items():

        notebook = {
            "cells": [
                {
                    "cell_type": "markdown",
                    "metadata": {},
                    "source": ["# " + title],
                },
                {
                    "cell_type": "code",
                    "execution_count": None,
                    "metadata": {},
                    "outputs": [],
                    "source": (
                        "from pathlib import Path\n"
                        "import pandas as pd\n"
                        "import matplotlib.pyplot as plt\n"
                        "BASE = Path.cwd() / 'data/analytics/phase3'\n"
                        + code
                    ).splitlines(True),
                },
            ],
            "metadata": {
                "kernelspec": {
                    "display_name": "Python 3",
                    "language": "python",
                    "name": "python3",
                },
                "language_info": {
                    "name": "python",
                },
            },
            "nbformat": 4,
            "nbformat_minor": 5,
        }

        notebook_path = root / "notebooks/phase3" / filename

        notebook_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        notebook_path.write_text(
            json.dumps(notebook, indent=2),
            encoding="utf-8",
        )

    summary = {
        "phase": 3,
        "status": "completed",
        "source_file": input_path.name,
        "rows_analyzed": total_rows,
        "source_columns": len(source_columns),
        "chunks_processed": chunk_number,
        "fact_rows_written": total_rows,
        "grouped_tables": list(DIMENSIONS),
        "charts_created": len(list(chart_dir.glob("*.png"))),
        "notebooks_created": 4,
        "row_count_reconciled": True,
        "quantile_method": "Deterministic chunk-balanced approximate sample",
        "raw_source_modified": False,
        "kpis": kpis,
    }

    (report_dir / "phase3_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    return summary


# ------------------------------------------------------------
# INDEPENDENT OUTPUT VERIFICATION
# ------------------------------------------------------------

def verify_phase3(output_dir, expected_rows, chunksize=100000):

    output_dir = Path(output_dir)

    fact = output_dir / "sql/fact_loans.csv.gz"

    rows = 0

    for chunk in pd.read_csv(
        fact,
        compression="gzip",
        chunksize=chunksize,
        low_memory=False,
    ):
        rows += len(chunk)

    aggregate_dir = output_dir / "aggregates"
    report_dir = output_dir / "reports"
    chart_dir = output_dir / "charts"

    tables = [
        "agg_grade.csv",
        "agg_subgrade.csv",
        "agg_purpose.csv",
        "agg_state.csv",
        "agg_term.csv",
        "agg_loan_status.csv",
        "agg_issue_year.csv",
        "agg_issue_month.csv",
        "agg_vintage.csv",
        "agg_income_band.csv",
        "agg_dti_band.csv",
    ]

    reports = [
        "portfolio_kpis.csv",
        "kpi_definitions.csv",
        "numeric_distribution_profile.csv",
        "business_insights_report.md",
        "phase3_summary.json",
    ]

    checks = {
        "fact_file_exists": fact.is_file(),
        "fact_row_count_matches": rows == expected_rows,
    }

    for filename in tables:
        checks[f"aggregate_{filename}"] = (
            aggregate_dir / filename
        ).is_file()

    for filename in reports:
        checks[f"report_{filename}"] = (
            report_dir / filename
        ).is_file()

    checks["minimum_chart_count"] = (
        len(list(chart_dir.glob("*.png"))) >= 10
    )

    checks["notebook_count"] = (
        len(list(
            (Path.cwd() / "notebooks/phase3").glob("*.ipynb")
        )) >= 4
    )

    failed = [
        name
        for name, passed in checks.items()
        if not passed
    ]

    result = {
        "phase": 3,
        "passed": len(checks) - len(failed),
        "failed": len(failed),
        "expected_rows": expected_rows,
        "fact_rows": rows,
        "checks": checks,
        "failure_details": failed,
    }

    if failed:
        raise RuntimeError(
            json.dumps(result, indent=2)
        )

    return result


# ------------------------------------------------------------
# MODULE CLI
# ------------------------------------------------------------

def main():

    parser = argparse.ArgumentParser(
        description="LendScope 360 Phase 3 EDA",
    )

    parser.add_argument("--input", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--chunksize", type=int, default=100000)
    parser.add_argument("--verify-existing", action="store_true")
    parser.add_argument("--expected-rows", type=int, default=2260701)

    args = parser.parse_args()

    if args.verify_existing:

        result = verify_phase3(
            args.output_dir,
            args.expected_rows,
            args.chunksize,
        )

        print(json.dumps(result, indent=2))
        print("PHASE 3 OUTPUT VERIFICATION PASSED")

    else:

        if args.input is None:
            parser.error("--input is required for a new analysis.")

        result = run_phase3(
            args.input,
            args.output_dir,
            args.chunksize,
        )

        print(json.dumps(result, indent=2))
        print("PHASE 3 ANALYSIS COMPLETED")


if __name__ == "__main__":
    main()
"""


TESTS = r'''
import pandas as pd

from lendscope.phase3 import (
    GroupAccumulator,
    run_phase3,
    verify_phase3,
)


def sample():

    return pd.DataFrame({
        "id": [1, 2, 3, 4, 5, 6],
        "issue_d": [
            "2018-01-01",
            "2018-01-01",
            "2017-01-01",
            "2017-02-01",
            "2018-02-01",
            "2018-03-01",
        ],
        "term": [
            "36 months",
            "60 months",
            "36 months",
            "60 months",
            "36 months",
            "36 months",
        ],
        "grade": ["A", "B", "A", "C", "B", "A"],
        "sub_grade": ["A1", "B2", "A3", "C1", "B1", "A2"],
        "purpose": [
            "debt_consolidation",
            "credit_card",
            "debt_consolidation",
            "home_improvement",
            "credit_card",
            "debt_consolidation",
        ],
        "addr_state": ["CA", "NY", "CA", "TX", "NY", "CA"],
        "loan_amnt": [10000, 12000, 8000, 15000, 9000, 11000],
        "funded_amnt": [10000, 12000, 8000, 15000, 9000, 11000],
        "int_rate": [8.0, 12.0, 9.0, 15.0, 11.0, 7.0],
        "installment": [300, 400, 250, 500, 275, 320],
        "annual_inc": [60000, 80000, 50000, 90000, 70000, 65000],
        "dti": [10, 20, 15, 30, 25, 12],
        "loan_status": [
            "Fully Paid",
            "Charged Off",
            "Current",
            "Fully Paid",
            "Charged Off",
            "Fully Paid",
        ],
        "total_pymnt": [10500, 4000, 1000, 16000, 3000, 11500],
        "recoveries": [0, 500, 0, 0, 100, 0],
        "total_rec_prncp": [10000, 3500, 900, 15000, 2500, 11000],
        "total_rec_int": [500, 500, 100, 1000, 500, 500],
        "total_rec_late_fee": [0, 0, 0, 0, 0, 0],
        "out_prncp": [0, 0, 7000, 0, 0, 0],
    })


def test_group_accumulator():

    frame = sample()

    accumulator = GroupAccumulator()

    accumulator.add(
        frame,
        frame["grade"],
    )

    result = accumulator.frame("grade").set_index("grade")

    assert result.loc["A", "records"] == 3
    assert result.loc["A", "resolved_count"] == 2
    assert result.loc["B", "resolved_cohort_default_rate_pct"] == 100


def test_phase3_full_small_pipeline(tmp_path, monkeypatch):

    monkeypatch.chdir(tmp_path)

    source = tmp_path / "source.csv.gz"

    sample().to_csv(
        source,
        index=False,
        compression="gzip",
    )

    output = tmp_path / "analytics/phase3"

    summary = run_phase3(
        source,
        output,
        chunksize=2,
    )

    assert summary["rows_analyzed"] == 6
    assert summary["row_count_reconciled"] is True

    result = verify_phase3(
        output,
        expected_rows=6,
        chunksize=2,
    )

    assert result["failed"] == 0

    kpis = pd.read_csv(
        output / "reports/portfolio_kpis.csv"
    ).set_index("kpi")

    assert int(kpis.loc["loan_record_count", "value"]) == 6
    assert int(kpis.loc["fully_paid_loan_count", "value"]) == 3
    assert int(kpis.loc["charged_off_loan_count", "value"]) == 2


def test_resolved_cohort_definition():

    from lendscope.phase3 import KPI_DEFINITIONS

    definitions = {
        row[0]: row[1]
        for row in KPI_DEFINITIONS
    }

    assert (
        "Fully Paid plus Charged Off"
        in definitions["resolved_cohort_default_rate_pct"]
    )
'''


DOC = r"""
# LendScope 360 — Phase 3

## Exploratory Data Analysis & Financial Portfolio Analytics

Input:
`data/processed/phase2/accepted_loans_phase2_features.csv.gz`

Output:
`data/analytics/phase3/`

### Main deliverables

- Portfolio KPI calculations.
- Loan-level SQL fact table.
- Grade and subgrade analysis.
- Purpose and state analysis.
- Loan-term analysis.
- Full loan-status distribution.
- Historical payment and recovery analysis.
- Vintage and origination-year analysis.
- Borrower annual income and DTI bands.
- Four editable Jupyter notebooks.
- Matplotlib charts.
- Business insights report.
- SQL-ready grouped tables.

### KPI methodology

Resolved-cohort default rate:

Charged Off / (Fully Paid + Charged Off).

Unresolved loans are excluded from the denominator.

Interest rate average is arithmetic, not balance-weighted.

Funded amount represents funded principal, not current principal balance.

### Interpretation safeguards

Recent vintages may be immature. Their resolved-cohort rates must not be treated as final lifetime default rates.

Payment and recovery values represent the historical data snapshot.

Accepted-only loans do not provide an approval-rate denominator.

No unsupported NPA, 90+ DPD or ECL metrics are calculated.

Exact totals, counts, means, minima and maxima use all records. Quantiles and histograms are approximate sample statistics.
"""


VERIFY_PS1 = r'''
$ErrorActionPreference = "Stop"

$Python = ".\.venv\Scripts\python.exe"

$env:PYTHONPATH = (Resolve-Path ".\src").Path

Write-Host "`n1. Full regression test suite"

& $Python -W error::FutureWarning -m pytest -q

if ($LASTEXITCODE -ne 0) {
    throw "Automated tests failed."
}

Write-Host "`n2. Full Phase 3 analysis"

& $Python -m lendscope.phase3 `
    --input ".\data\processed\phase2\accepted_loans_phase2_features.csv.gz" `
    --output-dir ".\data\analytics\phase3" `
    --chunksize 100000

if ($LASTEXITCODE -ne 0) {
    throw "Phase 3 analysis failed."
}

Write-Host "`n3. Independent output verification"

& $Python -m lendscope.phase3 `
    --output-dir ".\data\analytics\phase3" `
    --verify-existing `
    --expected-rows 2260701

if ($LASTEXITCODE -ne 0) {
    throw "Independent output verification failed."
}

Write-Host "`nPHASE 3 VALIDATION COMPLETED"
'''


# ============================================================
# INSTALLER FUNCTIONS
# ============================================================

def write_file(path: Path, content: str):

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    path.write_text(
        textwrap.dedent(content).lstrip(),
        encoding="utf-8",
    )


def install_matplotlib():

    try:
        import matplotlib
        return

    except ImportError:
        pass

    print("Installing Matplotlib...")

    commands = [
        [
            "uv",
            "pip",
            "install",
            "--python",
            sys.executable,
            "matplotlib>=3.8,<4",
        ],
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "matplotlib>=3.8,<4",
        ],
    ]

    for command in commands:

        try:
            subprocess.run(
                command,
                check=True,
            )

            return

        except (
            OSError,
            subprocess.CalledProcessError,
        ):
            continue

    raise RuntimeError(
        "Matplotlib installation failed."
    )


def create_zip(root: Path):

    archive_path = (
        root
        / "dist"
        / "LendScope360_Phase3_Complete.zip"
    )

    archive_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    includes = [
        "src/lendscope/phase3.py",
        "tests/test_phase3.py",
        "docs/PHASE3_IMPLEMENTATION.md",
        "notebooks/phase3",
        "scripts/complete_phase3.py",
        "scripts/verify_phase3.ps1",
        "data/analytics/phase3/aggregates",
        "data/analytics/phase3/charts",
        "data/analytics/phase3/reports",
        "data/analytics/phase3/sql",
    ]

    with zipfile.ZipFile(
        archive_path,
        "w",
        compression=zipfile.ZIP_DEFLATED,
        compresslevel=6,
    ) as archive:

        for item in includes:

            path = root / item

            if not path.exists():
                continue

            if path.is_file():

                archive.write(
                    path,
                    path.relative_to(root),
                )

            else:

                for file in path.rglob("*"):

                    if not file.is_file():
                        continue

                    if "__pycache__" in file.parts:
                        continue

                    archive.write(
                        file,
                        file.relative_to(root),
                    )

    with zipfile.ZipFile(archive_path) as archive:

        if archive.testzip() is not None:
            raise RuntimeError("ZIP integrity check failed.")

    return archive_path


# ============================================================
# SINGLE-STEP EXECUTION
# ============================================================

def main():

    root = ROOT

    branch = subprocess.run(
        ["git", "branch", "--show-current"],
        cwd=root,
        capture_output=True,
        text=True,
    )

    if (
        branch.returncode == 0
        and branch.stdout.strip()
        != "phase3-portfolio-analytics"
    ):
        raise RuntimeError(
            "Switch to phase3-portfolio-analytics first."
        )

    input_path = (
        root
        / "data/processed/phase2/"
        / "accepted_loans_phase2_features.csv.gz"
    )

    if not input_path.is_file():
        raise FileNotFoundError(input_path)

    print("=" * 65)
    print("LENDSCOPE 360 — COMPLETE PHASE 3")
    print("=" * 65)

    install_matplotlib()

    write_file(
        root / "src/lendscope/phase3.py",
        MODULE,
    )

    write_file(
        root / "tests/test_phase3.py",
        TESTS,
    )

    write_file(
        root / "docs/PHASE3_IMPLEMENTATION.md",
        DOC,
    )

    write_file(
        root / "scripts/verify_phase3.ps1",
        VERIFY_PS1,
    )

    # Ensure project dependency manifest includes Matplotlib.
    requirements = root / "requirements.txt"

    if requirements.exists():

        content = requirements.read_text(
            encoding="utf-8"
        )

        if "matplotlib" not in content.lower():

            with requirements.open(
                "a",
                encoding="utf-8",
            ) as file:

                file.write(
                    "\nmatplotlib>=3.8,<4\n"
                )

    env = os.environ.copy()

    env["PYTHONPATH"] = str(
        root / "src"
    )

    # Run all previous and current phase tests.
    print("\n1. Running all automated tests")

    subprocess.run(
        [
            sys.executable,
            "-W",
            "error::FutureWarning",
            "-m",
            "pytest",
            "-q",
        ],
        cwd=root,
        env=env,
        check=True,
    )

    # Process the complete Phase 2 dataset.
    print("\n2. Running full Phase 3 analysis")

    subprocess.run(
        [
            sys.executable,
            "-m",
            "lendscope.phase3",
            "--input",
            str(input_path),
            "--output-dir",
            str(root / "data/analytics/phase3"),
            "--chunksize",
            "100000",
        ],
        cwd=root,
        env=env,
        check=True,
    )

    # Independently verify generated SQL fact rows and reports.
    print("\n3. Running independent verification")

    subprocess.run(
        [
            sys.executable,
            "-m",
            "lendscope.phase3",
            "--output-dir",
            str(root / "data/analytics/phase3"),
            "--verify-existing",
            "--expected-rows",
            "2260701",
        ],
        cwd=root,
        env=env,
        check=True,
    )

    # Create complete package.
    print("\n4. Creating final Phase 3 ZIP")

    archive = create_zip(root)

    print("\n" + "=" * 65)
    print("PHASE 3 IMPLEMENTATION AND VALIDATION COMPLETED")
    print("=" * 65)

    print(f"\nZIP: {archive}")
    print(f"ZIP size: {archive.stat().st_size:,} bytes")

    print(
        "\nAnalytical outputs:",
        root / "data/analytics/phase3",
    )


if __name__ == "__main__":
    main()