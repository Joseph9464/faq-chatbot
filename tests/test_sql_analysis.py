import sqlite3
from contextlib import closing
from pathlib import Path

import pytest

from src.sql_analysis import AnalysisIntent, DemoSQL, UnsupportedAnalysis, parse_analysis


def test_demo_is_reproducible_across_restarts(tmp_path: Path):
    path = tmp_path / "sales.db"
    query = parse_analysis("Order count")
    assert DemoSQL(path).analyze(query)["rows"] == [[24]]
    assert DemoSQL(path).analyze(query)["rows"] == [[24]]


@pytest.mark.parametrize(
    "question",
    [
        "SELECT revenue FROM sales",
        "Order count in 2026",
        "Revenue between 2024 and 2025",
        "Revenue by region and by month",
        "Units sold in Europe",
        "Revenue for the East region in 2025",
        "Revenue outside North in 2025",
    ],
)
def test_unsupported_analytical_scope_is_rejected(question):
    with pytest.raises(UnsupportedAnalysis):
        parse_analysis(question)


def test_demo_does_not_initialize_an_existing_unrelated_database(tmp_path: Path):
    path = tmp_path / "unrelated.db"
    with closing(sqlite3.connect(path)) as connection, connection:
        connection.execute("CREATE TABLE existing_data (value TEXT)")
        connection.execute("INSERT INTO existing_data VALUES ('preserve me')")
    with pytest.raises(ValueError, match="dedicated"):
        DemoSQL(path)
    with closing(sqlite3.connect(path)) as connection:
        assert connection.execute("SELECT value FROM existing_data").fetchall() == [
            ("preserve me",)
        ]


def test_filter_is_passed_as_a_bound_parameter(tmp_path: Path):
    database = DemoSQL(tmp_path / "sales.db")
    unmatched = database.analyze(AnalysisIntent(metric="orders", region="Unknown region '"))
    assert unmatched["rows"] == [[0]]
    assert database.analyze(parse_analysis("Order count"))["rows"] == [[24]]


def test_product_filter_limits_sales(tmp_path: Path):
    database = DemoSQL(tmp_path / "sales.db")
    intent = parse_analysis("Revenue for the Atlas product in 2025")
    assert database.analyze(intent)["rows"] == [[4920.0]]
