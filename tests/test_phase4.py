from datetime import date

from lendscope.phase4 import (
    EXPECTED_SOURCE_COLUMNS,
    parse_source_date,
    income_band_for_value,
    dti_band_for_value,
    fico_band_for_value,
    term_months_for_value,
)


def test_phase3_source_contract():
    assert len(EXPECTED_SOURCE_COLUMNS) == 37
    assert len(set(EXPECTED_SOURCE_COLUMNS)) == 37
    assert EXPECTED_SOURCE_COLUMNS[0] == "id"
    assert EXPECTED_SOURCE_COLUMNS[-2:] == ["issue_year", "issue_month"]


def test_date_month_year():
    assert parse_source_date("Dec-2018") == date(2018, 12, 1)


def test_date_iso():
    assert parse_source_date("2018-12-15") == date(2018, 12, 15)


def test_date_iso_month():
    assert parse_source_date("2018-12") == date(2018, 12, 1)


def test_missing_date():
    assert parse_source_date(None) is None
    assert parse_source_date("") is None


def test_income_bands():
    assert income_band_for_value("24999") == "<25k"
    assert income_band_for_value("25000") == "25k-50k"
    assert income_band_for_value("50000") == "50k-75k"
    assert income_band_for_value("75000") == "75k-100k"
    assert income_band_for_value("100000") == "100k-150k"
    assert income_band_for_value("150000") == "150k+"


def test_income_missing():
    assert income_band_for_value(None) == "(Missing/invalid)"
    assert income_band_for_value("invalid") == "(Missing/invalid)"


def test_dti_bands():
    assert dti_band_for_value("0") == "0-10%"
    assert dti_band_for_value("10") == "10-20%"
    assert dti_band_for_value("20") == "20-30%"
    assert dti_band_for_value("30") == "30-40%"
    assert dti_band_for_value("40") == "40-100%"


def test_dti_invalid():
    assert dti_band_for_value("-1") == "(Missing/invalid)"
    assert dti_band_for_value("101") == "(Missing/invalid)"
    assert dti_band_for_value(None) == "(Missing/invalid)"


def test_fico_bands():
    assert fico_band_for_value("579") == "<580"
    assert fico_band_for_value("580") == "580-619"
    assert fico_band_for_value("620") == "620-659"
    assert fico_band_for_value("660") == "660-699"
    assert fico_band_for_value("700") == "700-739"
    assert fico_band_for_value("740") == "740-779"
    assert fico_band_for_value("780") == "780+"


def test_fico_invalid():
    assert fico_band_for_value("299") == "(Missing/invalid)"
    assert fico_band_for_value("851") == "(Missing/invalid)"


def test_term_month_parser():
    assert term_months_for_value("36 months") == 36
    assert term_months_for_value("60 months") == 60
    assert term_months_for_value("(Missing)") is None


def test_aggregate_contract():
    from lendscope.phase4 import AGGREGATE_SQL
    assert len(AGGREGATE_SQL) == 11