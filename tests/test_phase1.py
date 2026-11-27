import pandas as pd
import pytest

from lendscope.schema import normalize_column_name, inspect_header
from lendscope.preprocessing import clean_chunk, run_preprocessing
from lendscope.validation import validate_chunk
from lendscope.duplicates import DuplicateTracker
from lendscope.audit import run_audit
from lendscope.outliers import NumericReservoir


def test_normalize_column():
    assert normalize_column_name("Loan Amount-USD") == "loan_amount_usd"


def test_header_collision(tmp_path):
    source = tmp_path / "bad.csv"

    source.write_text(
        "Loan Amount,loan-amount\n100,200\n",
        encoding="utf-8",
    )

    assert inspect_header(source)["valid"] is False


def test_clean_chunk():
    frame = pd.DataFrame({
        "Loan Amount": [100],
        "Loan-Status": [" Fully Paid "],
        "Purpose": ["nan"],
    })

    result = clean_chunk(frame)

    assert list(result.columns) == [
        "loan_amount",
        "loan_status",
        "purpose",
    ]

    assert result.loc[0, "loan_status"] == "Fully Paid"
    assert pd.isna(result.loc[0, "purpose"])


def test_validation():
    frame = pd.DataFrame({
        "loan_amnt": [100, 0],
        "funded_amnt": [100, 10],
        "int_rate": [10, 105],
        "annual_inc": [50000, -2],
    })

    result = validate_chunk(frame)

    assert result["loan_amnt_nonpositive"] == 1
    assert result["interest_rate_outside_0_100"] == 1
    assert result["annual_income_negative"] == 1


def test_duplicate_tracking(tmp_path):
    tracker = DuplicateTracker(tmp_path / "test.sqlite3")

    try:
        tracker.add(
            pd.DataFrame({
                "id": [1, 2],
                "amount": [100, 200],
            })
        )

        tracker.add(
            pd.DataFrame({
                "id": [2, 3],
                "amount": [200, 300],
            })
        )

        result = tracker.summary()

        assert result["duplicate_rows"] == 1
        assert result["duplicate_loan_id_groups"] == 1

    finally:
        tracker.close()


def test_outlier_reservoir():
    reservoir = NumericReservoir(
        ["loan_amnt"],
        capacity=100,
    )

    reservoir.add(
        pd.DataFrame({
            "loan_amnt": range(200),
        })
    )

    assert len(reservoir.report()) == 1


def test_audit_pipeline(tmp_path):
    source = tmp_path / "sample.csv.gz"

    pd.DataFrame({
        "id": [1, 2, 2, 4],
        "loan_amnt": [100, 200, 200, 1000],
        "funded_amnt": [100, 200, 200, 900],
        "int_rate": [10, 12, 12, 15],
        "grade": ["A", "B", "B", "C"],
    }).to_csv(
        source,
        index=False,
        compression="gzip",
    )

    result = run_audit(
        source,
        tmp_path / "audit",
        chunksize=2,
        sample_size=100,
    )

    assert result["row_count"] == 4
    assert result["duplicate_analysis"]["duplicate_rows"] == 1


def test_preprocessing_pipeline(tmp_path):
    source = tmp_path / "source.csv.gz"

    pd.DataFrame({
        "id": [1, 2, 3],
        "Loan Status": [
            "Current",
            "Fully Paid",
            "Charged Off",
        ],
    }).to_csv(
        source,
        index=False,
        compression="gzip",
    )

    output = tmp_path / "cleaned.csv.gz"

    result = run_preprocessing(
        source,
        output,
        chunksize=2,
    )

    assert result["rows_read"] == 3
    assert result["rows_written"] == 3
    assert result["row_count_reconciled"]

    assert len(
        pd.read_csv(output, compression="gzip")
    ) == 3
