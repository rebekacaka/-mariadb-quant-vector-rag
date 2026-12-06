"""Unit tests for the pure parts of quantrag.plan_stats (no database)."""

import pytest

from quantrag.plan_stats import STATEMENTS, first_read, row_recall, statement_params


def test_first_read_is_the_first_plan_row() -> None:
    plan = [{"table": "a", "key": "title"}, {"table": "c", "key": "article_id"}]
    assert first_read(plan) == ("a", "title")


def test_first_read_without_key_gives_empty_string() -> None:
    assert first_read([{"table": "c", "key": None}]) == ("c", "")


def test_first_read_of_empty_plan_raises() -> None:
    with pytest.raises(ValueError):
        first_read([])


@pytest.mark.parametrize("name", list(STATEMENTS))
def test_parameters_match_placeholders(name: str) -> None:
    sql, exact_sql = STATEMENTS[name]
    params = statement_params(name, b"\x00" * 1536)
    assert sql.count("%s") == len(params) == exact_sql.count("%s")


@pytest.mark.parametrize("name", list(STATEMENTS))
def test_only_the_exact_statement_ignores_the_index(name: str) -> None:
    sql, exact_sql = STATEMENTS[name]
    assert "IGNORE INDEX" not in sql
    assert "IGNORE INDEX (embedding)" in exact_sql
    # the exact statement is the same search with the index switched off
    assert exact_sql.replace(" IGNORE INDEX (embedding)", "").split() == sql.split()


def test_unknown_statement_raises() -> None:
    with pytest.raises(KeyError):
        statement_params("other", b"")


def test_row_recall_compares_whole_rows() -> None:
    truth = [("A", 0.1), ("B", 0.2)]
    assert row_recall([("A", 0.1), ("C", 0.3)], truth) == 0.5
    assert row_recall([("A", 0.1), ("B", 0.2)], truth) == 1.0
    assert row_recall([], []) == 1.0
