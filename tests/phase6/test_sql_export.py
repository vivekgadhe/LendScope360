from pathlib import Path

from lendscope.phase6.sql_export import (
    aggregate_dimensions,
    parse_env_file,
)


def test_parse_environment_file(tmp_path: Path):

    env_file = tmp_path / ".env.phase4"

    env_file.write_text(
        """
# Database configuration
LENDSCOPE_DB_HOST=127.0.0.1
LENDSCOPE_DB_PORT=5434
LENDSCOPE_DB_NAME="lendscope_warehouse"
LENDSCOPE_DB_PASSWORD='test-password'
""",
        encoding="utf-8",
    )

    result = parse_env_file(env_file)

    assert result["LENDSCOPE_DB_HOST"] == "127.0.0.1"
    assert result["LENDSCOPE_DB_PORT"] == "5434"
    assert result["LENDSCOPE_DB_NAME"] == "lendscope_warehouse"
    assert result["LENDSCOPE_DB_PASSWORD"] == "test-password"


def test_portfolio_aggregate_dimensions():

    result = aggregate_dimensions(
        "portfolio_by_risk_band",
        {"risk_band": "High"},
    )

    assert result == ("High", "(All)")


def test_grade_aggregate_dimensions():

    result = aggregate_dimensions(
        "risk_by_grade",
        {
            "grade": "C",
            "risk_band": "Medium",
        },
    )

    assert result == ("C", "Medium")


def test_purpose_aggregate_dimensions():

    result = aggregate_dimensions(
        "risk_by_purpose",
        {
            "purpose": "debt_consolidation",
            "risk_band": "Low",
        },
    )

    assert result == ("debt_consolidation", "Low")


def test_geographic_aggregate_dimensions():

    result = aggregate_dimensions(
        "risk_by_geography",
        {
            "addr_state": "CA",
            "risk_band": "High",
        },
    )

    assert result == ("CA", "High")


def test_historical_aggregate_dimensions():

    result = aggregate_dimensions(
        "predicted_vs_historical",
        {
            "cohort_split": "test",
            "risk_band": "Medium",
        },
    )

    assert result == ("test", "Medium")
