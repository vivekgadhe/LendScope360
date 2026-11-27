from __future__ import annotations

import argparse
import csv
import json
import os
import re
import shutil
import subprocess
import sys
import textwrap
import uuid
import zipfile

from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# LENDSCOPE 360 - PHASE 2
# Advanced Data Cleaning & Financial Feature Engineering
# ============================================================

PROJECT_ROOT = (
    Path(__file__).resolve().parents[1]
    if Path(__file__).resolve().parent.name == "scripts"
    else Path(__file__).resolve().parents[2]
)

IS_INSTALLER = (
    Path(__file__).resolve().name.lower()
    == "complete_phase2.py"
)


# ------------------------------------------------------------
# 1. DATA DICTIONARY
# ------------------------------------------------------------

FIELD_DESCRIPTIONS = {
    "id": "LendingClub loan listing identifier.",
    "member_id": "LendingClub borrower member identifier.",
    "loan_amnt": "Loan amount requested by the borrower.",
    "funded_amnt": "Total amount committed to the loan.",
    "funded_amnt_inv": "Amount committed by investors.",
    "term": "Number of scheduled loan repayment months.",
    "int_rate": "Interest rate assigned to the loan.",
    "installment": "Scheduled monthly loan installment.",
    "grade": "LendingClub assigned loan grade.",
    "sub_grade": "LendingClub assigned loan subgrade.",
    "emp_title": "Employment title supplied by the borrower.",
    "emp_length": "Borrower employment length.",
    "home_ownership": "Reported or credit-reported home ownership.",
    "annual_inc": "Borrower self-reported annual income.",
    "verification_status": "Income verification status.",
    "issue_d": "Month in which the loan was funded.",
    "loan_status": "Current or terminal loan outcome status.",
    "pymnt_plan": "Indicates whether a payment plan was established.",
    "url": "LendingClub loan listing URL.",
    "desc": "Borrower-provided loan description.",
    "purpose": "Borrower-provided loan purpose category.",
    "title": "Borrower-provided loan title.",
    "zip_code": "Partial borrower ZIP code.",
    "addr_state": "Borrower-reported US state.",
    "dti": "Debt-to-income ratio.",
    "delinq_2yrs": "Credit-file delinquency incidences in the prior two years.",
    "earliest_cr_line": "Month the earliest reported credit line was opened.",
    "inq_last_6mths": "Credit inquiries during the previous six months.",
    "mths_since_last_delinq": "Months since the last reported delinquency.",
    "mths_since_last_record": "Months since the last public record.",
    "open_acc": "Number of open credit accounts.",
    "pub_rec": "Number of derogatory public records.",
    "revol_bal": "Total revolving credit balance.",
    "revol_util": "Revolving credit utilization percentage.",
    "total_acc": "Total number of credit accounts.",
    "initial_list_status": "Initial loan listing status.",
    "out_prncp": "Outstanding principal balance.",
    "out_prncp_inv": "Outstanding investor principal balance.",
    "total_pymnt": "Total payments received.",
    "total_pymnt_inv": "Investor portion of payments received.",
    "total_rec_prncp": "Principal received to date.",
    "total_rec_int": "Interest received to date.",
    "total_rec_late_fee": "Late fees received.",
    "recoveries": "Post-charge-off recovery amount.",
    "collection_recovery_fee": "Collection recovery fee.",
    "last_pymnt_d": "Date of the last payment.",
    "last_pymnt_amnt": "Amount of the last payment.",
    "next_pymnt_d": "Next scheduled payment date.",
    "last_credit_pull_d": "Most recent credit pull date.",
    "application_type": "Individual or joint loan application.",
    "annual_inc_joint": "Combined self-reported annual income.",
    "dti_joint": "Joint applicants' debt-to-income ratio.",
    "verification_status_joint": "Joint applicants' income verification status.",
    "fico_range_low": "Lower bound of the assigned FICO range.",
    "fico_range_high": "Upper bound of the assigned FICO range.",
    "last_fico_range_low": "Latest reported lower FICO range.",
    "last_fico_range_high": "Latest reported upper FICO range.",
    "policy_code": "LendingClub policy code.",
    "disbursement_method": "Loan disbursement method.",
    "debt_settlement_flag": "Indicator of debt settlement.",
    "settlement_status": "Debt settlement status.",
    "settlement_date": "Debt settlement date.",
    "settlement_amount": "Debt settlement amount.",
    "settlement_percentage": "Settlement percentage.",
    "settlement_term": "Settlement term.",
}


IDENTIFIER_FIELDS = {
    "id",
    "member_id",
    "url",
}

TARGET_FIELDS = {
    "loan_status",
}

FREE_TEXT_FIELDS = {
    "emp_title",
    "desc",
    "title",
    "zip_code",
}

AT_ISSUANCE_FIELDS = {
    "funded_amnt",
    "funded_amnt_inv",
    "int_rate",
    "installment",
    "grade",
    "sub_grade",
    "issue_d",
    "initial_list_status",
    "disbursement_method",
}

APPLICATION_FIELDS = {
    "loan_amnt",
    "term",
    "emp_length",
    "home_ownership",
    "annual_inc",
    "verification_status",
    "purpose",
    "addr_state",
    "dti",
    "delinq_2yrs",
    "earliest_cr_line",
    "inq_last_6mths",
    "mths_since_last_delinq",
    "mths_since_last_record",
    "open_acc",
    "pub_rec",
    "revol_bal",
    "revol_util",
    "total_acc",
    "application_type",
    "annual_inc_joint",
    "dti_joint",
    "verification_status_joint",
    "sec_app_fico_range_low",
    "sec_app_fico_range_high",
    "sec_app_inq_last_6mths",
    "sec_app_mort_acc",
    "sec_app_open_acc",
    "sec_app_revol_util",
    "sec_app_open_act_il",
    "sec_app_num_rev_accts",
    "sec_app_chargeoff_within_12_mths",
    "sec_app_collections_12_mths_ex_med",
    "sec_app_mths_since_last_major_derog",
    "sec_app_earliest_cr_line",
    "revol_bal_joint",
}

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


# ------------------------------------------------------------
# 2. FEATURE DEFINITIONS AND LINEAGE
# ------------------------------------------------------------

FEATURE_SPECS = [
    ("p2_term_months", "term", "Extract month count from loan term.", "application"),
    ("p2_emp_length_years_est", "emp_length", "Employment length in years; less than one year encoded as 0.5 and ten-plus as 10.0.", "application"),
    ("p2_grade_risk_ordinal", "grade", "Ordinal grade A=1 through G=7; higher means riskier assigned grade.", "issuance"),
    ("p2_subgrade_risk_ordinal", "sub_grade", "Ordinal subgrade A1=1 through G5=35.", "issuance"),
    ("p2_issue_year", "issue_d", "Year of loan issue.", "issuance"),
    ("p2_issue_month", "issue_d", "Month number of loan issue.", "issuance"),
    ("p2_credit_history_months_at_issue", "earliest_cr_line, issue_d", "Months between earliest credit line and loan issue; negative histories are invalid.", "issuance"),
    ("p2_fico_midpoint", "fico_range_low, fico_range_high", "Midpoint of a valid FICO range.", "application"),
    ("p2_fico_range_width", "fico_range_low, fico_range_high", "Width of a valid FICO range.", "application"),
    ("p2_loan_amnt_validated", "loan_amnt", "Positive requested loan amount; invalid values become missing in this companion feature.", "application"),
    ("p2_funded_amnt_validated", "funded_amnt", "Positive funded amount; invalid values become missing in this companion feature.", "issuance"),
    ("p2_annual_inc_validated", "annual_inc", "Non-negative reported annual income.", "application"),
    ("p2_int_rate_validated_pct", "int_rate", "Interest rate constrained to the broad 0-100 diagnostic range.", "issuance"),
    ("p2_dti_validated_pct", "dti", "DTI retained only within 0-100; source field is preserved.", "application"),
    ("p2_revol_util_validated_pct", "revol_util", "Revolving utilization retained only within 0-100; source field is preserved.", "application"),
    ("p2_is_joint_application", "application_type", "1 for joint, 0 for individual, missing when unrecognized.", "application"),
    ("p2_household_annual_income_validated", "annual_inc, annual_inc_joint, application_type", "Individual or joint annual income selected according to application type.", "application"),
    ("p2_household_dti_validated_pct", "dti, dti_joint, application_type", "Individual or joint DTI selected according to application type and validated.", "application"),
    ("p2_loan_to_household_income_ratio", "loan_amnt, annual_inc, annual_inc_joint, application_type", "Requested loan amount divided by applicable household annual income.", "application"),
    ("p2_installment_to_household_monthly_income_ratio", "installment, annual_inc, annual_inc_joint, application_type", "Monthly installment divided by household monthly income; issuance-time feature.", "issuance"),
    ("p2_funded_to_requested_ratio", "funded_amnt, loan_amnt", "Funded amount divided by requested amount.", "issuance"),
    ("p2_log_loan_amnt", "loan_amnt", "Natural log of one plus a valid positive requested loan amount.", "application"),
    ("p2_log_annual_inc", "annual_inc", "Natural log of one plus valid non-negative annual income.", "application"),
    ("p2_revolving_balance_to_income_ratio", "revol_bal, annual_inc", "Revolving balance divided by positive annual income.", "application"),
    ("p2_open_to_total_account_ratio", "open_acc, total_acc", "Open accounts divided by positive total accounts.", "application"),
    ("p2_has_recent_2yr_delinquency", "delinq_2yrs", "Indicator that reported two-year delinquencies are greater than zero.", "application"),
    ("p2_has_public_record", "pub_rec", "Indicator that public records are greater than zero.", "application"),
    ("p2_duplicate_loan_id_flag", "id, Phase 1 duplicate_loan_ids.csv", "Flag for loan IDs identified as duplicated in Phase 1; records are retained.", "not_predictor"),
]


QUALITY_RULES = {
    "p2_flag_loan_amount_nonpositive": (
        "loan_amnt",
        "ERROR",
        "Requested amount must be positive."
    ),
    "p2_flag_funded_amount_nonpositive": (
        "funded_amnt",
        "ERROR",
        "Funded amount must be positive."
    ),
    "p2_flag_funded_exceeds_requested": (
        "funded_amnt, loan_amnt",
        "REVIEW",
        "Funded amount exceeds requested amount; investigate source semantics."
    ),
    "p2_flag_income_negative": (
        "annual_inc",
        "WARNING",
        "Negative income requires review."
    ),
    "p2_flag_interest_rate_out_of_range": (
        "int_rate",
        "WARNING",
        "Interest rate outside broad 0-100 range."
    ),
    "p2_flag_dti_out_of_range": (
        "dti",
        "REVIEW",
        "DTI outside broad 0-100 range; possible source sentinel."
    ),
    "p2_flag_revol_util_out_of_range": (
        "revol_util",
        "REVIEW",
        "Revolving utilization outside broad 0-100 range."
    ),
    "p2_flag_fico_out_of_range": (
        "fico_range_low, fico_range_high",
        "WARNING",
        "FICO value outside broad 300-850 range."
    ),
    "p2_flag_fico_range_inverted": (
        "fico_range_low, fico_range_high",
        "ERROR",
        "FICO lower range exceeds upper range."
    ),
    "p2_flag_credit_line_after_issue": (
        "earliest_cr_line, issue_d",
        "ERROR",
        "Earliest credit line occurs after loan issue date."
    ),
    "p2_flag_term_unrecognized": (
        "term",
        "REVIEW",
        "Term value not recognized as 36 or 60 months."
    ),
    "p2_flag_grade_unrecognized": (
        "grade",
        "REVIEW",
        "Grade value not recognized as A through G."
    ),
    "p2_flag_installment_nonpositive": (
        "installment",
        "WARNING",
        "Installment is non-positive."
    ),
    "p2_flag_duplicate_loan_id": (
        "id",
        "REVIEW",
        "Loan identifier appears in Phase 1 duplicate-ID report."
    ),
    "p2_flag_missing_core_fields": (
        "loan_amnt, annual_inc, issue_d",
        "REVIEW",
        "One or more core fields are missing."
    ),
}


P2_FEATURE_COLUMNS = [
    "p2_term_months",
    "p2_emp_length_years_est",
    "p2_grade_risk_ordinal",
    "p2_subgrade_risk_ordinal",
    "p2_issue_year",
    "p2_issue_month",
    "p2_credit_history_months_at_issue",
    "p2_fico_midpoint",
    "p2_fico_range_width",
    "p2_loan_amnt_validated",
    "p2_funded_amnt_validated",
    "p2_annual_inc_validated",
    "p2_int_rate_validated_pct",
    "p2_dti_validated_pct",
    "p2_revol_util_validated_pct",
    "p2_is_joint_application",
    "p2_household_annual_income_validated",
    "p2_household_dti_validated_pct",
    "p2_loan_to_household_income_ratio",
    "p2_installment_to_household_monthly_income_ratio",
    "p2_funded_to_requested_ratio",
    "p2_log_loan_amnt",
    "p2_log_annual_inc",
    "p2_revolving_balance_to_income_ratio",
    "p2_open_to_total_account_ratio",
    "p2_has_recent_2yr_delinquency",
    "p2_has_public_record",
    "p2_duplicate_loan_id_flag",
    *QUALITY_RULES.keys(),
]


# ------------------------------------------------------------
# 3. FIELD CLASSIFICATION AND LEAKAGE PREVENTION
# ------------------------------------------------------------

def classify_source_field(column: str) -> dict:
    if column in IDENTIFIER_FIELDS:
        return {
            "classification": "identifier",
            "predictor_eligibility": "EXCLUDE",
            "availability_stage": "not_predictor",
            "reason": "Identifier or URL; not a predictive feature.",
        }

    if column in TARGET_FIELDS:
        return {
            "classification": "outcome",
            "predictor_eligibility": "TARGET_ONLY",
            "availability_stage": "post_outcome",
            "reason": "Loan outcome; target only, never a predictor.",
        }

    if column in POST_ORIGINATION_FIELDS:
        return {
            "classification": "loan_servicing_or_outcome",
            "predictor_eligibility": "EXCLUDE",
            "availability_stage": "post_origination",
            "reason": "Post-origination payment, recovery, hardship or settlement data.",
        }

    if column in FREE_TEXT_FIELDS:
        return {
            "classification": "free_text_or_high_cardinality",
            "predictor_eligibility": "EXCLUDE_PENDING_SPECIAL_REVIEW",
            "availability_stage": "application_metadata",
            "reason": "Free text, high-cardinality or sensitive-granularity field.",
        }

    if column in AT_ISSUANCE_FIELDS:
        return {
            "classification": "loan_issuance",
            "predictor_eligibility": "ISSUANCE_ONLY",
            "availability_stage": "at_issuance",
            "reason": "Known at issuance; may be unavailable at pre-approval.",
        }

    if column in APPLICATION_FIELDS:
        return {
            "classification": "application_or_borrower_profile",
            "predictor_eligibility": "APPLICATION_CANDIDATE",
            "availability_stage": "application",
            "reason": "Candidate application-time field; verify period-specific availability.",
        }

    if column in FOLLOWUP_REVIEW_FIELDS or column in {
        "pymnt_plan",
        "hardship_flag",
    }:
        return {
            "classification": "borrower_profile_followup_or_timing_ambiguous",
            "predictor_eligibility": "REQUIRES_POINT_IN_TIME_REVIEW",
            "availability_stage": "timing_unconfirmed",
            "reason": "Do not use until the source snapshot timing is confirmed.",
        }

    if column == "policy_code":
        return {
            "classification": "metadata",
            "predictor_eligibility": "EXCLUDE",
            "availability_stage": "metadata",
            "reason": "Policy metadata; check variation before analysis.",
        }

    return {
        "classification": "unmapped_source_field",
        "predictor_eligibility": "REQUIRES_SOURCE_REVIEW",
        "availability_stage": "unconfirmed",
        "reason": "Definition or point-in-time availability requires confirmation.",
    }


# ------------------------------------------------------------
# 4. CHUNK TRANSFORMATION HELPERS
# ------------------------------------------------------------

def _text(frame: pd.DataFrame, column: str) -> pd.Series:
    if column not in frame.columns:
        return pd.Series(
            pd.NA,
            index=frame.index,
            dtype="string",
        )

    return frame[column].astype("string").str.strip()


def _numeric(frame: pd.DataFrame, column: str) -> pd.Series:
    values = _text(frame, column)
    values = values.str.replace("%", "", regex=False)
    values = values.str.replace(",", "", regex=False)

    parsed = pd.to_numeric(values, errors="coerce")

    numeric_values = parsed.to_numpy(
        dtype="float64",
        na_value=np.nan,
    )

    return pd.Series(
        numeric_values,
        index=frame.index,
        dtype="float64",
    )


def _date(frame: pd.DataFrame, column: str) -> pd.Series:
    values = _text(frame, column)

    parsed = pd.to_datetime(
        values,
        format="%Y-%m-%d",
        errors="coerce",
    )

    remaining = parsed.isna() & values.notna()

    if remaining.any():
        parsed.loc[remaining] = pd.to_datetime(
            values.loc[remaining],
            format="%b-%Y",
            errors="coerce",
        )

    remaining = parsed.isna() & values.notna()

    if remaining.any():
        parsed.loc[remaining] = pd.to_datetime(
            values.loc[remaining],
            format="mixed",
            errors="coerce",
        )

    return parsed


def _flag(mask: pd.Series) -> pd.Series:
    return mask.fillna(False).astype("int8")


def _normalise_id(value: object) -> str:
    text = str(value).strip()

    if text.endswith(".0"):
        text = text[:-2]

    return text


def load_duplicate_ids(path: Path | None) -> set[str]:
    if path is None or not Path(path).is_file():
        return set()

    result = set()

    with Path(path).open(
        "r",
        encoding="utf-8-sig",
        newline="",
    ) as handle:
        reader = csv.DictReader(handle)

        for row in reader:
            value = row.get("loan_id")

            if value:
                result.add(_normalise_id(value))

    return result


# ------------------------------------------------------------
# 5. FEATURE ENGINEERING
# ------------------------------------------------------------

def build_phase2_features(
    frame: pd.DataFrame,
    duplicate_ids: set[str] | None = None,
) -> pd.DataFrame:

    duplicate_ids = duplicate_ids or set()

    if set(P2_FEATURE_COLUMNS).intersection(frame.columns):
        raise ValueError(
            "Input already contains Phase 2 features. "
            "Use the Phase 1 cleaned dataset as input."
        )

    output = pd.DataFrame(index=frame.index)

    loan = _numeric(frame, "loan_amnt")
    funded = _numeric(frame, "funded_amnt")
    income = _numeric(frame, "annual_inc")
    interest = _numeric(frame, "int_rate")
    installment = _numeric(frame, "installment")
    dti = _numeric(frame, "dti")
    revol_util = _numeric(frame, "revol_util")

    annual_valid = income.where(income.ge(0))
    loan_valid = loan.where(loan.gt(0))
    funded_valid = funded.where(funded.gt(0))
    interest_valid = interest.where(interest.between(0, 100))
    dti_valid = dti.where(dti.between(0, 100))
    revol_valid = revol_util.where(revol_util.between(0, 100))

    # Term
    term_text = _text(frame, "term")

    term_months = pd.to_numeric(
        term_text.str.extract(r"(\d+)", expand=False),
        errors="coerce",
    )

    output["p2_term_months"] = term_months

    # Employment length
    emp_text = _text(frame, "emp_length").str.lower()

    employment = pd.to_numeric(
        emp_text.str.extract(r"(\d+)", expand=False),
        errors="coerce",
    ).astype("float64")

    employment.loc[
        emp_text.str.contains(r"<\s*1", na=False)
    ] = 0.5

    employment.loc[
        emp_text.str.contains(r"10\s*\+", na=False)
    ] = 10.0

    output["p2_emp_length_years_est"] = employment

    # LendingClub grade
    grade = _text(frame, "grade").str.upper()

    grade_map = {
        "A": 1,
        "B": 2,
        "C": 3,
        "D": 4,
        "E": 5,
        "F": 6,
        "G": 7,
    }

    output["p2_grade_risk_ordinal"] = grade.map(grade_map)

    subgrade = _text(frame, "sub_grade").str.upper()

    subgrade_parts = subgrade.str.extract(
        r"^([A-G])([1-5])$"
    )

    letter_order = subgrade_parts[0].map({
        "A": 0,
        "B": 1,
        "C": 2,
        "D": 3,
        "E": 4,
        "F": 5,
        "G": 6,
    })

    digit_order = pd.to_numeric(
        subgrade_parts[1],
        errors="coerce",
    )

    output["p2_subgrade_risk_ordinal"] = (
        letter_order * 5 + digit_order
    )

    # Dates and credit history
    issue_date = _date(frame, "issue_d")
    credit_date = _date(frame, "earliest_cr_line")

    output["p2_issue_year"] = issue_date.dt.year
    output["p2_issue_month"] = issue_date.dt.month

    history_months = (
        (issue_date.dt.year - credit_date.dt.year) * 12
        + issue_date.dt.month
        - credit_date.dt.month
    )

    history_valid = (
        issue_date.notna()
        & credit_date.notna()
        & history_months.ge(0)
    )

    output["p2_credit_history_months_at_issue"] = (
        history_months.where(history_valid)
    )

    # FICO validation
    fico_low = _numeric(frame, "fico_range_low")
    fico_high = _numeric(frame, "fico_range_high")

    fico_valid = (
        fico_low.between(300, 850)
        & fico_high.between(300, 850)
        & fico_low.le(fico_high)
    )

    output["p2_fico_midpoint"] = (
        (fico_low + fico_high) / 2
    ).where(fico_valid)

    output["p2_fico_range_width"] = (
        fico_high - fico_low
    ).where(fico_valid)

    # Validated companion fields
    output["p2_loan_amnt_validated"] = loan_valid
    output["p2_funded_amnt_validated"] = funded_valid
    output["p2_annual_inc_validated"] = annual_valid
    output["p2_int_rate_validated_pct"] = interest_valid
    output["p2_dti_validated_pct"] = dti_valid
    output["p2_revol_util_validated_pct"] = revol_valid

    # Joint application handling
    application_type = _text(
        frame,
        "application_type",
    ).str.lower()

    joint = pd.Series(
        pd.NA,
        index=frame.index,
        dtype="Int8",
    )

    joint.loc[
        application_type.str.contains("joint", na=False)
    ] = 1

    joint.loc[
        application_type.str.contains("individual", na=False)
    ] = 0

    output["p2_is_joint_application"] = joint

    joint_income = _numeric(frame, "annual_inc_joint")
    joint_income = joint_income.where(joint_income.ge(0))

    household_income = pd.Series(
        np.nan,
        index=frame.index,
        dtype="float64",
    )

    individual_mask = joint.eq(0).fillna(False)
    joint_mask = joint.eq(1).fillna(False)

    household_income.loc[individual_mask] = (
        annual_valid.loc[individual_mask]
    )

    household_income.loc[joint_mask] = (
        joint_income.loc[joint_mask]
    )

    output[
        "p2_household_annual_income_validated"
    ] = household_income

    dti_joint = _numeric(frame, "dti_joint")
    dti_joint_valid = dti_joint.where(
        dti_joint.between(0, 100)
    )

    household_dti = pd.Series(
        np.nan,
        index=frame.index,
        dtype="float64",
    )

    household_dti.loc[individual_mask] = (
        dti_valid.loc[individual_mask]
    )

    household_dti.loc[joint_mask] = (
        dti_joint_valid.loc[joint_mask]
    )

    output[
        "p2_household_dti_validated_pct"
    ] = household_dti

    # Financial ratios
    output[
        "p2_loan_to_household_income_ratio"
    ] = loan_valid / household_income.where(
        household_income.gt(0)
    )

    output[
        "p2_installment_to_household_monthly_income_ratio"
    ] = installment.where(
        installment.gt(0)
    ) / (
        household_income.where(
            household_income.gt(0)
        ) / 12
    )

    output["p2_funded_to_requested_ratio"] = (
        funded_valid / loan_valid
    )

    output["p2_log_loan_amnt"] = np.log1p(
        loan_valid
    )

    output["p2_log_annual_inc"] = np.log1p(
        annual_valid
    )

    revol_balance = _numeric(frame, "revol_bal")

    output[
        "p2_revolving_balance_to_income_ratio"
    ] = (
        revol_balance.where(revol_balance.ge(0))
        / annual_valid.where(annual_valid.gt(0))
    )

    open_accounts = _numeric(frame, "open_acc")
    total_accounts = _numeric(frame, "total_acc")

    output[
        "p2_open_to_total_account_ratio"
    ] = (
        open_accounts.where(open_accounts.ge(0))
        / total_accounts.where(total_accounts.gt(0))
    )

    # Binary indicators
    delinq = _numeric(frame, "delinq_2yrs")
    public_records = _numeric(frame, "pub_rec")

    output["p2_has_recent_2yr_delinquency"] = (
        (delinq > 0).where(delinq.notna())
    )

    output["p2_has_public_record"] = (
        (public_records > 0).where(public_records.notna())
    )

    # Duplicate identifier flag from Phase 1
    identifiers = _text(frame, "id").map(
        lambda value: (
            _normalise_id(value)
            if pd.notna(value)
            else ""
        )
    )

    output["p2_duplicate_loan_id_flag"] = (
        identifiers.isin(duplicate_ids).astype("int8")
    )

    # --------------------------------------------------------
    # Financial and data-quality flags
    # --------------------------------------------------------

    output["p2_flag_loan_amount_nonpositive"] = _flag(
        loan.notna() & loan.le(0)
    )

    output["p2_flag_funded_amount_nonpositive"] = _flag(
        funded.notna() & funded.le(0)
    )

    output["p2_flag_funded_exceeds_requested"] = _flag(
        funded.notna()
        & loan.notna()
        & funded.gt(loan)
    )

    output["p2_flag_income_negative"] = _flag(
        income.notna() & income.lt(0)
    )

    output["p2_flag_interest_rate_out_of_range"] = _flag(
        interest.notna() & ~interest.between(0, 100)
    )

    output["p2_flag_dti_out_of_range"] = _flag(
        dti.notna() & ~dti.between(0, 100)
    )

    output["p2_flag_revol_util_out_of_range"] = _flag(
        revol_util.notna()
        & ~revol_util.between(0, 100)
    )

    output["p2_flag_fico_out_of_range"] = _flag(
        fico_low.notna()
        & ~fico_low.between(300, 850)
    ) + _flag(
        fico_high.notna()
        & ~fico_high.between(300, 850)
    )

    output["p2_flag_fico_range_inverted"] = _flag(
        fico_low.notna()
        & fico_high.notna()
        & fico_low.gt(fico_high)
    )

    output["p2_flag_credit_line_after_issue"] = _flag(
        credit_date.notna()
        & issue_date.notna()
        & credit_date.gt(issue_date)
    )

    output["p2_flag_term_unrecognized"] = _flag(
        term_text.notna()
        & ~term_months.isin([36, 60])
    )

    output["p2_flag_grade_unrecognized"] = _flag(
        grade.notna()
        & ~grade.isin(list(grade_map))
    )

    output["p2_flag_installment_nonpositive"] = _flag(
        installment.notna()
        & installment.le(0)
    )

    output["p2_flag_duplicate_loan_id"] = (
        output["p2_duplicate_loan_id_flag"]
    )

    output["p2_flag_missing_core_fields"] = _flag(
        loan.isna()
        | income.isna()
        | issue_date.isna()
    )

    # Keep output in a stable order.
    output = output[P2_FEATURE_COLUMNS]

    return pd.concat(
        [frame, output],
        axis=1,
    )


# ------------------------------------------------------------
# 6. DATA QUALITY AND FEATURE STATISTICS
# ------------------------------------------------------------

class FeatureAccumulator:

    def __init__(self):
        self.stats = {
            feature: {
                "rows": 0,
                "missing": 0,
                "valid_count": 0,
                "sum": 0.0,
                "min": None,
                "max": None,
            }
            for feature in P2_FEATURE_COLUMNS
        }

    def add(self, frame: pd.DataFrame) -> None:
        for column in P2_FEATURE_COLUMNS:
            values = pd.to_numeric(
                frame[column],
                errors="coerce",
            )

            stats = self.stats[column]

            stats["rows"] += len(values)
            stats["missing"] += int(values.isna().sum())

            valid = values.dropna()

            if valid.empty:
                continue

            stats["valid_count"] += len(valid)
            stats["sum"] += float(valid.sum())

            current_min = float(valid.min())
            current_max = float(valid.max())

            stats["min"] = (
                current_min
                if stats["min"] is None
                else min(stats["min"], current_min)
            )

            stats["max"] = (
                current_max
                if stats["max"] is None
                else max(stats["max"], current_max)
            )

    def dataframe(self) -> pd.DataFrame:
        rows = []

        for feature, stats in self.stats.items():
            count = stats["rows"]
            valid_count = stats["valid_count"]

            rows.append({
                "feature": feature,
                "row_count": count,
                "missing_count": stats["missing"],
                "missing_pct": (
                    stats["missing"] * 100 / count
                    if count
                    else 0
                ),
                "min": stats["min"],
                "max": stats["max"],
                "mean": (
                    stats["sum"] / valid_count
                    if valid_count
                    else None
                ),
            })

        return pd.DataFrame(rows)


# ------------------------------------------------------------
# 7. SOURCE DATA DICTIONARY
# ------------------------------------------------------------

def field_group(column: str) -> str:

    if column in IDENTIFIER_FIELDS:
        return "identifiers_and_metadata"

    if column in TARGET_FIELDS:
        return "loan_outcome"

    if column in POST_ORIGINATION_FIELDS:
        return "loan_servicing_followup"

    if column in FREE_TEXT_FIELDS:
        return "borrower_free_text_or_geography"

    if column in AT_ISSUANCE_FIELDS:
        return "loan_at_issuance"

    if column in APPLICATION_FIELDS:
        return "application_and_borrower_profile"

    if column in FOLLOWUP_REVIEW_FIELDS:
        return "borrower_financial_profile_followup"

    return "other_or_unmapped"


def build_data_dictionary(
    columns: list[str],
    first_dtypes: dict,
    dtype_variants: dict,
    missing_counts: dict,
    total_rows: int,
) -> pd.DataFrame:

    rows = []

    for column in columns:
        classification = classify_source_field(column)

        rows.append({
            "column": column,
            "observed_dtype": first_dtypes[column],
            "dtypes_observed": ";".join(
                sorted(dtype_variants[column])
            ),
            "dtype_changed_across_chunks": (
                len(dtype_variants[column]) > 1
            ),
            "missing_count": missing_counts[column],
            "missing_pct": (
                missing_counts[column] * 100 / total_rows
                if total_rows
                else 0
            ),
            "business_group": field_group(column),
            "definition": FIELD_DESCRIPTIONS.get(
                column,
                "Definition requires confirmation against the matching source-version data dictionary.",
            ),
            "predictor_eligibility": classification[
                "predictor_eligibility"
            ],
            "availability_stage": classification[
                "availability_stage"
            ],
            "eligibility_reason": classification["reason"],
        })

    for feature, source, description, stage in FEATURE_SPECS:
        rows.append({
            "column": feature,
            "observed_dtype": "derived_numeric",
            "dtypes_observed": "derived_numeric",
            "dtype_changed_across_chunks": False,
            "missing_count": None,
            "missing_pct": None,
            "business_group": "engineered_feature",
            "definition": description,
            "predictor_eligibility": (
                "NOT_PREDICTOR"
                if stage == "not_predictor"
                else stage.upper()
            ),
            "availability_stage": stage,
            "eligibility_reason": (
                "Derived from documented source columns; inspect lineage."
            ),
        })

    return pd.DataFrame(rows)


def build_feature_lineage() -> pd.DataFrame:
    return pd.DataFrame([
        {
            "feature": feature,
            "source_columns": source,
            "formula_or_definition": description,
            "availability_stage": stage,
            "imputation": "None",
            "source_fields_modified": False,
        }
        for feature, source, description, stage in FEATURE_SPECS
    ])


def build_feature_eligibility(
    source_columns: list[str],
) -> pd.DataFrame:

    rows = []

    for column in source_columns:
        details = classify_source_field(column)

        rows.append({
            "field": column,
            **details,
            "is_engineered": False,
        })

    for feature, source, description, stage in FEATURE_SPECS:
        eligible = stage != "not_predictor"

        rows.append({
            "field": feature,
            "classification": "engineered_feature",
            "predictor_eligibility": (
                stage.upper()
                if eligible
                else "NOT_PREDICTOR"
            ),
            "availability_stage": stage,
            "reason": description,
            "is_engineered": True,
        })

    for flag in QUALITY_RULES:
        rows.append({
            "field": flag,
            "classification": "quality_diagnostic",
            "predictor_eligibility": "EXCLUDE",
            "availability_stage": "diagnostic",
            "reason": "Quality flags are diagnostic, not predictive features.",
            "is_engineered": True,
        })

    return pd.DataFrame(rows)


# ------------------------------------------------------------
# 8. CLEANING POLICY LOG
# ------------------------------------------------------------

CLEANING_POLICIES = [
    ("loan_amnt", "Positive values retained in validated companion; invalid values become missing there.", "PRESERVE_SOURCE_AND_FLAG"),
    ("funded_amnt", "Positive values retained in validated companion.", "PRESERVE_SOURCE_AND_FLAG"),
    ("annual_inc", "Negative income becomes missing in validated companion; zero is retained but ratio denominators require positive income.", "PRESERVE_SOURCE_AND_FLAG"),
    ("int_rate", "Values outside broad 0-100 range flagged and excluded from validated companion.", "PRESERVE_SOURCE_AND_FLAG"),
    ("dti", "Values outside broad 0-100 range flagged and excluded from validated companion; no sentinel replacement.", "PRESERVE_SOURCE_AND_FLAG"),
    ("revol_util", "Values outside broad 0-100 range flagged and excluded from validated companion; no clipping.", "PRESERVE_SOURCE_AND_FLAG"),
    ("fico_range_low/high", "FICO ranges validated against broad 300-850 bounds and ordering.", "PRESERVE_SOURCE_AND_FLAG"),
    ("emp_length", "Mapped to estimated years; less than one year uses 0.5 and ten-plus uses 10.", "DERIVED_ESTIMATE"),
    ("term", "Month count extracted; unexpected terms are flagged.", "DERIVED_AND_FLAG"),
    ("earliest_cr_line", "Credit history duration calculated at issue; future credit-line dates flagged.", "DERIVED_AND_FLAG"),
    ("duplicate loan IDs", "Duplicate IDs retained and flagged for source review.", "RETAIN_AND_REVIEW"),
    ("missing values", "No global imputation or blanket row deletion.", "PRESERVE_AND_REPORT"),
    ("outliers", "No automatic clipping or deletion; diagnostics from Phase 1 remain available.", "PRESERVE_AND_REVIEW"),
]


# ------------------------------------------------------------
# 9. REPORT AND PIPELINE HELPERS
# ------------------------------------------------------------

def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    temporary = path.with_name(
        f".{path.name}.{uuid.uuid4().hex}.tmp"
    )

    try:
        temporary.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

        os.replace(temporary, path)

    finally:
        temporary.unlink(missing_ok=True)


def iter_chunks(path: Path, chunksize: int):
    yield from pd.read_csv(
        path,
        compression="infer",
        chunksize=chunksize,
        low_memory=False,
        encoding="utf-8-sig",
    )


def count_csv_rows(path: Path, chunksize: int) -> tuple[int, int]:
    rows = 0
    columns = None

    for chunk in iter_chunks(path, chunksize):
        if columns is None:
            columns = list(chunk.columns)
        elif list(chunk.columns) != columns:
            raise ValueError(
                "Output column structure changed while reading."
            )

        rows += len(chunk)

    return rows, len(columns or [])


def build_quality_summary(counts: dict) -> pd.DataFrame:
    rows = []

    for rule, (column, severity, description) in QUALITY_RULES.items():
        rows.append({
            "rule": rule,
            "source_column": column,
            "severity": severity,
            "records_flagged": counts.get(rule, 0),
            "interpretation": description,
            "automatic_row_deletion": False,
        })

    return pd.DataFrame(rows)


def write_phase2_reports(
    report_dir: Path,
    source_columns: list[str],
    first_dtypes: dict,
    dtype_variants: dict,
    missing_counts: dict,
    row_count: int,
    quality_counts: dict,
    feature_accumulator: FeatureAccumulator,
    duplicate_ids_path: Path | None,
    summary: dict,
) -> None:

    report_dir.mkdir(parents=True, exist_ok=True)

    dictionary = build_data_dictionary(
        source_columns,
        first_dtypes,
        dtype_variants,
        missing_counts,
        row_count,
    )

    dictionary.to_csv(
        report_dir / "data_dictionary.csv",
        index=False,
    )

    build_feature_lineage().to_csv(
        report_dir / "feature_lineage.csv",
        index=False,
    )

    build_feature_eligibility(source_columns).to_csv(
        report_dir / "feature_eligibility.csv",
        index=False,
    )

    build_quality_summary(quality_counts).to_csv(
        report_dir / "data_quality_summary.csv",
        index=False,
    )

    feature_accumulator.dataframe().to_csv(
        report_dir / "feature_quality_summary.csv",
        index=False,
    )

    cleaning_log = pd.DataFrame([
        {
            "source_field_or_topic": field,
            "decision": decision,
            "policy": policy,
            "source_modified": False,
            "automatic_row_deletion": False,
        }
        for field, decision, policy in CLEANING_POLICIES
    ])

    cleaning_log.to_csv(
        report_dir / "cleaning_decision_log.csv",
        index=False,
    )

    duplicate_output = report_dir / "duplicate_id_review.csv"

    if duplicate_ids_path and duplicate_ids_path.is_file():
        duplicate_frame = pd.read_csv(
            duplicate_ids_path,
            dtype={"loan_id": "string"},
        )
    else:
        duplicate_frame = pd.DataFrame(
            columns=["loan_id", "occurrences"]
        )

    duplicate_frame["recommended_action"] = (
        "Retain source record; investigate duplicate ID before any deduplication."
    )

    duplicate_frame.to_csv(
        duplicate_output,
        index=False,
    )

    write_json(
        report_dir / "phase2_summary.json",
        summary,
    )

    quality_frame = build_quality_summary(quality_counts)

    report = [
        "# LendScope 360 — Phase 2 Report",
        "",
        "## Dataset processing",
        "",
        f"- Source rows: {row_count:,}",
        f"- Output rows: {summary['output_rows']:,}",
        f"- Source columns: {summary['source_columns']}",
        f"- Output columns: {summary['output_columns']}",
        f"- Derived features: {len(P2_FEATURE_COLUMNS)}",
        f"- Row reconciliation: {summary['row_count_reconciled']}",
        "",
        "## Data quality flags",
        "",
        quality_frame.to_string(index=False),
        "",
        "## Feature engineering",
        "",
        build_feature_lineage().to_string(index=False),
        "",
        "## Cleaning policy",
        "",
        "- Original source columns are preserved.",
        "- Invalid values are flagged and validated companion features are created.",
        "- Missing values are not blanket-imputed.",
        "- No rows are automatically deleted.",
        "- Outliers are not automatically clipped.",
        "- Duplicate loan IDs are retained and flagged.",
        "- Post-origination outcomes are excluded from predictive eligibility.",
        "- Ambiguous timing fields require source-level confirmation.",
        "",
        "## Model leakage safeguards",
        "",
        "Loan status is an outcome, not a predictor.",
        "Payment, recovery, collection, hardship and settlement fields are excluded.",
        "Issuance-only fields are not automatically eligible for pre-approval models.",
        "",
    ]

    (report_dir / "phase2_report.md").write_text(
        "\n".join(report),
        encoding="utf-8",
    )


# ------------------------------------------------------------
# 10. COMPLETE PHASE 2 PIPELINE
# ------------------------------------------------------------

def run_phase2(
    input_path: Path,
    output_path: Path,
    report_dir: Path,
    chunksize: int = 100_000,
    duplicate_ids_path: Path | None = None,
) -> dict:

    input_path = Path(input_path)
    output_path = Path(output_path)
    report_dir = Path(report_dir)

    if not input_path.is_file():
        raise FileNotFoundError(input_path)

    if input_path.resolve() == output_path.resolve():
        raise ValueError("Phase 2 cannot overwrite its input dataset.")

    if chunksize < 1:
        raise ValueError("chunksize must be positive.")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)

    duplicate_ids = load_duplicate_ids(
        duplicate_ids_path
    )

    temporary = output_path.with_name(
        f".{output_path.stem}.{uuid.uuid4().hex}.tmp.gz"
    )

    rows_read = 0
    rows_written = 0
    chunks_processed = 0

    source_columns = None
    first_dtypes = {}
    dtype_variants = defaultdict(set)
    missing_counts = defaultdict(int)

    quality_counts = {
        rule: 0
        for rule in QUALITY_RULES
    }

    feature_accumulator = FeatureAccumulator()

    try:
        for chunk in iter_chunks(input_path, chunksize):
            current_columns = list(chunk.columns)

            if source_columns is None:
                source_columns = current_columns

                required = {
                    "loan_amnt",
                    "annual_inc",
                    "issue_d",
                }

                missing_required = required.difference(
                    source_columns
                )

                if missing_required:
                    raise ValueError(
                        f"Required source fields missing: {sorted(missing_required)}"
                    )

                for column in source_columns:
                    first_dtypes[column] = str(
                        chunk[column].dtype
                    )

            elif current_columns != source_columns:
                raise ValueError(
                    "Source schema changed during processing."
                )

            for column in source_columns:
                dtype_variants[column].add(
                    str(chunk[column].dtype)
                )

                missing_counts[column] += int(
                    chunk[column].isna().sum()
                )

            enriched = build_phase2_features(
                chunk,
                duplicate_ids,
            )

            rows_read += len(chunk)
            rows_written += len(enriched)
            chunks_processed += 1

            for rule in QUALITY_RULES:
                quality_counts[rule] += int(
                    enriched[rule].sum()
                )

            feature_accumulator.add(enriched)

            enriched.to_csv(
                temporary,
                mode="w" if chunks_processed == 1 else "a",
                header=chunks_processed == 1,
                index=False,
                compression="gzip",
            )

            print(
                f"Phase 2: processed {rows_read:,} records",
                flush=True,
            )

        if chunks_processed == 0:
            raise ValueError("Input dataset contains no records.")

        if rows_read != rows_written:
            raise RuntimeError(
                f"Row reconciliation failed: {rows_read} != {rows_written}"
            )

        print(
            "\nVerifying the complete generated feature dataset...",
            flush=True,
        )

        output_rows, output_columns = count_csv_rows(
            temporary,
            chunksize,
        )

        if output_rows != rows_read:
            raise RuntimeError(
                f"Independent output verification failed: "
                f"{output_rows} != {rows_read}"
            )

        os.replace(temporary, output_path)

        summary = {
            "phase": 2,
            "status": "completed",
            "source_file": input_path.name,
            "output_file": output_path.name,
            "source_rows": rows_read,
            "rows_read": rows_read,
            "rows_written": rows_written,
            "output_rows": output_rows,
            "source_columns": len(source_columns),
            "output_columns": output_columns,
            "derived_feature_count": len(P2_FEATURE_COLUMNS),
            "chunks_processed": chunks_processed,
            "chunksize": chunksize,
            "row_count_reconciled": (
                rows_read == rows_written == output_rows
            ),
            "duplicate_id_reference_available": (
                duplicate_ids_path is not None
                and Path(duplicate_ids_path).is_file()
            ),
            "duplicate_ids_in_reference": len(duplicate_ids),
            "quality_flag_counts": quality_counts,
            "source_modified": False,
            "rows_deleted": 0,
            "blanket_imputation": False,
            "automatic_outlier_removal": False,
            "predictor_leakage_policy": (
                "Outcome, post-origination and uncertain-timing fields "
                "are classified separately."
            ),
        }

        write_phase2_reports(
            report_dir,
            source_columns,
            first_dtypes,
            dtype_variants,
            missing_counts,
            rows_read,
            quality_counts,
            feature_accumulator,
            duplicate_ids_path,
            summary,
        )

        return summary

    finally:
        temporary.unlink(missing_ok=True)


# ------------------------------------------------------------
# 11. FINAL VERIFICATION
# ------------------------------------------------------------

def verify_phase2(
    input_path: Path,
    output_path: Path,
    report_dir: Path,
    chunksize: int = 100_000,
) -> dict:

    input_path = Path(input_path)
    output_path = Path(output_path)
    report_dir = Path(report_dir)

    if not output_path.is_file():
        raise FileNotFoundError(output_path)

    summary_file = report_dir / "phase2_summary.json"

    if not summary_file.is_file():
        raise FileNotFoundError(summary_file)

    summary = json.loads(
        summary_file.read_text(encoding="utf-8")
    )

    output_rows, output_columns = count_csv_rows(
        output_path,
        chunksize,
    )

    checks = {
        "output_exists": output_path.is_file(),
        "output_rows_match_summary": (
            output_rows == summary["output_rows"]
        ),
        "input_output_rows_match": (
            output_rows == summary["source_rows"]
        ),
        "row_reconciliation_recorded": (
            summary["row_count_reconciled"] is True
        ),
        "output_columns_match": (
            output_columns == summary["output_columns"]
        ),
    }

    required_reports = [
        "phase2_summary.json",
        "phase2_report.md",
        "data_dictionary.csv",
        "feature_lineage.csv",
        "feature_eligibility.csv",
        "data_quality_summary.csv",
        "feature_quality_summary.csv",
        "cleaning_decision_log.csv",
        "duplicate_id_review.csv",
    ]

    for filename in required_reports:
        path = report_dir / filename

        checks[f"report_{filename}"] = (
            path.is_file()
            and path.stat().st_size > 0
        )

    failed = [
        name
        for name, passed in checks.items()
        if not passed
    ]

    result = {
        "phase": 2,
        "checks": checks,
        "passed": len(checks) - len(failed),
        "failed": len(failed),
        "failure_details": failed,
        "output_rows": output_rows,
        "output_columns": output_columns,
    }

    if failed:
        raise RuntimeError(
            json.dumps(result, indent=2)
        )

    return result


# ------------------------------------------------------------
# 12. MODULE CLI
# ------------------------------------------------------------

def cli_main() -> None:
    parser = argparse.ArgumentParser(
        description="LendScope 360 Phase 2 feature engineering."
    )

    parser.add_argument(
        "--input",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--output",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--report-dir",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--duplicate-ids",
        type=Path,
        default=None,
    )

    parser.add_argument(
        "--chunksize",
        type=int,
        default=100_000,
    )

    parser.add_argument(
        "--verify-existing",
        action="store_true",
    )

    args = parser.parse_args()

    if args.verify_existing:
        result = verify_phase2(
            args.input,
            args.output,
            args.report_dir,
            args.chunksize,
        )
        print(json.dumps(result, indent=2))
        print("\nPHASE 2 OUTPUT VERIFICATION PASSED")

    else:
        result = run_phase2(
            args.input,
            args.output,
            args.report_dir,
            args.chunksize,
            args.duplicate_ids,
        )

        print(json.dumps(result, indent=2))
        print("\nPHASE 2 PIPELINE COMPLETED")


# ------------------------------------------------------------
# 13. AUTOMATED TESTS CREATED BY INSTALLER
# ------------------------------------------------------------

TEST_SOURCE = r'''
import pandas as pd

from lendscope.phase2 import (
    build_phase2_features,
    classify_source_field,
    run_phase2,
    verify_phase2,
)


def sample_frame():
    return pd.DataFrame({
        "id": [1, 2],
        "loan_amnt": [12000, 12000],
        "funded_amnt": [12000, 11000],
        "term": ["36 months", "60 months"],
        "int_rate": [10, 30],
        "installment": [500, 500],
        "grade": ["A", "G"],
        "sub_grade": ["A1", "G5"],
        "emp_length": ["10+ years", "< 1 year"],
        "annual_inc": [60000, 0],
        "issue_d": ["2018-01-01", "2018-01-01"],
        "earliest_cr_line": ["2008-01-01", "2018-02-01"],
        "dti": [20, 999],
        "revol_util": [50, 125],
        "fico_range_low": [700, 700],
        "fico_range_high": [704, 696],
        "application_type": ["Individual", "Joint App"],
        "annual_inc_joint": [None, 80000],
        "dti_joint": [None, 25],
        "delinq_2yrs": [0, 2],
        "pub_rec": [0, 1],
        "open_acc": [5, 4],
        "total_acc": [10, 8],
        "revol_bal": [1000, 2000],
        "loan_status": ["Fully Paid", "Charged Off"],
    })


def test_feature_engineering():
    result = build_phase2_features(
        sample_frame(),
        duplicate_ids={"2"},
    )

    assert result.loc[0, "p2_term_months"] == 36
    assert result.loc[1, "p2_term_months"] == 60

    assert result.loc[0, "p2_emp_length_years_est"] == 10
    assert result.loc[1, "p2_emp_length_years_est"] == 0.5

    assert result.loc[0, "p2_grade_risk_ordinal"] == 1
    assert result.loc[1, "p2_grade_risk_ordinal"] == 7

    assert result.loc[0, "p2_dti_validated_pct"] == 20
    assert pd.isna(result.loc[1, "p2_dti_validated_pct"])

    assert result.loc[0, "p2_credit_history_months_at_issue"] == 120
    assert pd.isna(result.loc[1, "p2_credit_history_months_at_issue"])

    assert result.loc[0, "p2_fico_midpoint"] == 702
    assert pd.isna(result.loc[1, "p2_fico_midpoint"])

    assert result.loc[1, "p2_household_annual_income_validated"] == 80000

    assert result.loc[1, "p2_duplicate_loan_id_flag"] == 1


def test_leakage_classification():
    assert classify_source_field("loan_amnt")["predictor_eligibility"] == "APPLICATION_CANDIDATE"

    assert classify_source_field("issue_d")["predictor_eligibility"] == "ISSUANCE_ONLY"

    assert classify_source_field("loan_status")["predictor_eligibility"] == "TARGET_ONLY"

    assert classify_source_field("total_pymnt")["predictor_eligibility"] == "EXCLUDE"

    assert classify_source_field("last_pymnt_d")["predictor_eligibility"] == "EXCLUDE"


def test_feature_pipeline_and_verification(tmp_path):
    source = tmp_path / "source.csv.gz"

    sample_frame().to_csv(
        source,
        index=False,
        compression="gzip",
    )

    duplicate_file = tmp_path / "duplicate_ids.csv"

    pd.DataFrame({
        "loan_id": ["2"],
        "occurrences": [2],
    }).to_csv(
        duplicate_file,
        index=False,
    )

    output = tmp_path / "output.csv.gz"
    report_dir = tmp_path / "reports"

    summary = run_phase2(
        source,
        output,
        report_dir,
        chunksize=1,
        duplicate_ids_path=duplicate_file,
    )

    assert summary["source_rows"] == 2
    assert summary["rows_written"] == 2
    assert summary["row_count_reconciled"] is True

    result = verify_phase2(
        source,
        output,
        report_dir,
        chunksize=1,
    )

    assert result["failed"] == 0

    loaded = pd.read_csv(
        output,
        compression="gzip",
    )

    assert len(loaded) == 2
    assert "p2_loan_to_household_income_ratio" in loaded.columns

    assert (report_dir / "data_dictionary.csv").exists()
    assert (report_dir / "feature_lineage.csv").exists()
    assert (report_dir / "feature_eligibility.csv").exists()
'''


PHASE2_DOCUMENTATION = r'''
# LendScope 360 — Phase 2

## Advanced Data Cleaning & Financial Feature Engineering

### Input

The Phase 1 validated dataset:

`data/processed/accepted_loans_cleaned.csv.gz`

### Main output

`data/processed/phase2/accepted_loans_phase2_features.csv.gz`

### Reports

- data_dictionary.csv
- feature_lineage.csv
- feature_eligibility.csv
- data_quality_summary.csv
- feature_quality_summary.csv
- cleaning_decision_log.csv
- duplicate_id_review.csv
- phase2_summary.json
- phase2_report.md

### Cleaning policy

The project preserves the original source fields.

It creates validated companion features for loan amount, funded amount,
annual income, interest rate, DTI, revolving utilization and FICO.

It does not perform blanket imputation, automatic row deletion or automatic
outlier clipping.

Duplicate loan identifiers are retained and flagged for investigation.

### Feature engineering

Generated features cover:

- Loan term
- Employment length
- LendingClub grade and subgrade
- Issue year/month
- Credit history duration at issue
- FICO midpoint and range width
- Validated financial measures
- Joint application and household income
- Loan-to-income ratio
- Installment-to-household-monthly-income ratio
- Funded-to-requested ratio
- Log-transformed loan amount and income
- Revolving balance-to-income ratio
- Open-to-total-account ratio
- Delinquency and public-record indicators

Employment length uses an explicitly documented estimate:
less than one year is encoded as 0.5 years, and ten-plus years as 10 years.

### Leakage prevention

The eligibility report distinguishes:

- Application candidates
- Issuance-only variables
- Outcome fields
- Post-origination servicing fields
- Free-text or high-cardinality fields
- Fields requiring point-in-time confirmation

Loan status is never a predictor.

Post-origination payments, recoveries, collection, hardship and settlement
fields are excluded.

Fields with uncertain timing are not automatically eligible.

### Limitations

The feature-eligibility classifications are conservative project policies.
Confirm them against the precise observation date and modelling decision point
before using them in a predictive model.

Source descriptions not embedded in this implementation are marked for
data-dictionary confirmation rather than guessed.

No expected credit loss, approval rate or NPA metric is fabricated.
'''


VERIFY_PS1 = r'''
$ErrorActionPreference = "Stop"

$Python = ".\.venv\Scripts\python.exe"

$env:PYTHONPATH = (Resolve-Path ".\src").Path

Write-Host "`n1. Automated tests"

& $Python -m pytest -q

if ($LASTEXITCODE -ne 0) {
    throw "Phase 2 tests failed."
}

Write-Host "`n2. Existing output verification"

& $Python -m lendscope.phase2 `
    --input ".\data\processed\accepted_loans_cleaned.csv.gz" `
    --output ".\data\processed\phase2\accepted_loans_phase2_features.csv.gz" `
    --report-dir ".\data\reports\phase2_complete" `
    --verify-existing

if ($LASTEXITCODE -ne 0) {
    throw "Phase 2 output verification failed."
}

Write-Host "`nPHASE 2 VERIFICATION PASSED"
'''


# ------------------------------------------------------------
# 14. ZIP PACKAGE
# ------------------------------------------------------------

def create_phase2_zip(root: Path) -> Path:
    destination = root / "dist"
    destination.mkdir(parents=True, exist_ok=True)

    archive_path = (
        destination / "LendScope360_Phase2_Complete.zip"
    )

    include_files = [
        "README.md",
        "pyproject.toml",
        "requirements.txt",
        ".gitignore",
        "src/lendscope",
        "tests",
        "docs",
        "scripts/complete_phase2.py",
        "scripts/verify_phase2.ps1",
    ]

    with zipfile.ZipFile(
        archive_path,
        "w",
        compression=zipfile.ZIP_DEFLATED,
        compresslevel=6,
    ) as archive:

        for item in include_files:
            path = root / item

            if not path.exists():
                continue

            if path.is_file():
                archive.write(
                    path,
                    path.relative_to(root),
                )
                continue

            for file in path.rglob("*"):
                if not file.is_file():
                    continue

                if any(
                    part in {
                        "__pycache__",
                        ".pytest_cache",
                        ".venv",
                    }
                    for part in file.parts
                ):
                    continue

                archive.write(
                    file,
                    file.relative_to(root),
                )

    with zipfile.ZipFile(archive_path, "r") as archive:
        bad_file = archive.testzip()

        if bad_file is not None:
            raise RuntimeError(
                f"ZIP integrity failed at {bad_file}"
            )

    return archive_path


# ------------------------------------------------------------
# 15. SINGLE-STEP PHASE 2 INSTALLER
# ------------------------------------------------------------

def run_command(
    command: list[str],
    root: Path,
    env: dict,
) -> None:

    result = subprocess.run(
        command,
        cwd=root,
        env=env,
        check=False,
    )

    if result.returncode != 0:
        raise RuntimeError(
            f"Command failed with exit code {result.returncode}: "
            f"{command}"
        )


def installer_main() -> None:
    root = Path(__file__).resolve().parents[1]

    print("=" * 65)
    print("LENDSCOPE 360 — COMPLETE PHASE 2")
    print("=" * 65)

    branch = subprocess.run(
        ["git", "branch", "--show-current"],
        cwd=root,
        capture_output=True,
        text=True,
    )

    if branch.returncode == 0:
        current = branch.stdout.strip()

        if current != "phase2-feature-engineering":
            raise RuntimeError(
                "Switch to phase2-feature-engineering before "
                "running the Phase 2 installer."
            )

    input_path = (
        root / "data/processed/accepted_loans_cleaned.csv.gz"
    )

    duplicate_path = (
        root
        / "data/reports/phase1_complete/duplicate_loan_ids.csv"
    )

    output_path = (
        root
        / "data/processed/phase2/"
        / "accepted_loans_phase2_features.csv.gz"
    )

    report_dir = root / "data/reports/phase2_complete"

    if not input_path.is_file():
        raise FileNotFoundError(
            "Phase 1 cleaned dataset was not found: "
            f"{input_path}"
        )

    if not duplicate_path.is_file():
        raise FileNotFoundError(
            "Phase 1 duplicate-ID report was not found: "
            f"{duplicate_path}"
        )

    # Install this same complete source file as the Phase 2 module.
    module_path = root / "src/lendscope/phase2.py"
    module_path.parent.mkdir(parents=True, exist_ok=True)

    module_path.write_text(
        Path(__file__).read_text(encoding="utf-8"),
        encoding="utf-8",
    )

    # Install Phase 2 tests and documentation.
    test_path = root / "tests/test_phase2.py"
    test_path.parent.mkdir(parents=True, exist_ok=True)
    test_path.write_text(TEST_SOURCE, encoding="utf-8")

    docs_path = root / "docs/PHASE2_IMPLEMENTATION.md"
    docs_path.parent.mkdir(parents=True, exist_ok=True)
    docs_path.write_text(
        PHASE2_DOCUMENTATION,
        encoding="utf-8",
    )

    verify_path = root / "scripts/verify_phase2.ps1"
    verify_path.parent.mkdir(parents=True, exist_ok=True)
    verify_path.write_text(
        VERIFY_PS1,
        encoding="utf-8",
    )

    env = os.environ.copy()
    env["PYTHONPATH"] = str(root / "src")

    # 1. All Phase 1 and Phase 2 tests.
    print("\n1. Running all automated tests")

    run_command(
        [
            sys.executable,
            "-m",
            "pytest",
            "-q",
        ],
        root,
        env,
    )

    # 2. Complete Phase 2 processing on the Phase 1 output.
    print("\n2. Running complete Phase 2 dataset processing")

    run_command(
        [
            sys.executable,
            "-m",
            "lendscope.phase2",
            "--input",
            str(input_path),
            "--output",
            str(output_path),
            "--report-dir",
            str(report_dir),
            "--duplicate-ids",
            str(duplicate_path),
            "--chunksize",
            "100000",
        ],
        root,
        env,
    )

    # 3. Independent final output verification.
    print("\n3. Independently verifying Phase 2 outputs")

    run_command(
        [
            sys.executable,
            "-m",
            "lendscope.phase2",
            "--input",
            str(input_path),
            "--output",
            str(output_path),
            "--report-dir",
            str(report_dir),
            "--verify-existing",
        ],
        root,
        env,
    )

    # 4. Produce ZIP.
    print("\n4. Creating complete Phase 2 ZIP")

    archive = create_phase2_zip(root)

    print("\n" + "=" * 65)
    print("PHASE 2 IMPLEMENTATION AND VALIDATION COMPLETED")
    print("=" * 65)

    print(f"\nZIP: {archive}")
    print(f"ZIP size: {archive.stat().st_size:,} bytes")

    print(f"\nFeature dataset: {output_path}")
    print(f"Reports: {report_dir}")


if __name__ == "__main__":
    if IS_INSTALLER:
        installer_main()
    else:
        cli_main()