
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
