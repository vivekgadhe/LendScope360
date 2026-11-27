import pandas as pd
from lendscope.audit import run_audit
from lendscope.preprocessing import clean_chunk, run_preprocessing

def test_clean_chunk():
    df = pd.DataFrame({"Loan Amount": [100], "Loan-Status": [" Fully Paid "]})
    result = clean_chunk(df)
    assert list(result.columns) == ["loan_amount", "loan_status"]
    assert result.loc[0, "loan_status"] == "Fully Paid"

def test_audit_and_preprocess_gzip(tmp_path):
    source = tmp_path / "sample.csv.gz"
    pd.DataFrame({"loan_amnt": [100, None, 300], "grade": ["A", "B", "A"]}).to_csv(
        source, index=False, compression="gzip")
    audit = run_audit(source, tmp_path / "audit", chunksize=2)
    assert audit["row_count"] == 3
    assert (tmp_path / "audit" / "missing_values.csv").exists()
    output = tmp_path / "clean.csv"
    result = run_preprocessing(source, output, chunksize=1)
    assert result["rows_written"] == 3
    assert len(pd.read_csv(output)) == 3
