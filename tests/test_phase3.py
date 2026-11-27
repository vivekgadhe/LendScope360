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
