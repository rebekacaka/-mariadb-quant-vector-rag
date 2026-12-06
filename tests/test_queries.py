"""Unit tests for ``quantrag.queries``: parameter order of each statement and plan reading.

The parameter count is checked against the number of ``%s`` in each statement, so a statement and
its builder cannot drift apart unnoticed.

Usage: .venv/bin/python -m pytest tests/test_queries.py -v
"""

import pytest

from quantrag.queries import (ADMITTED_SQL, DIVERSE_CANDIDATES, DIVERSE_SQL, FILTERED_EXACT_SQL,
                              FILTERED_INDEX_SQL, FILTERED_OVERSAMPLE_SQL, HYBRID_SEARCH_SQL,
                              VECTOR_SQL, diverse_params, filter_params, filtered_params,
                              hybrid_params, oversample_params, plan_rows, uses_vector_index,
                              vector_params)

V = b"\x00" * 1536


def test_parameter_counts_match_the_statements() -> None:
    assert VECTOR_SQL.count("%s") == len(vector_params(V, 5))
    assert FILTERED_INDEX_SQL.count("%s") == len(filtered_params(V, "risk", 80, 5))
    assert FILTERED_EXACT_SQL.count("%s") == len(filtered_params(V, "risk", 80, 5))
    assert FILTERED_OVERSAMPLE_SQL.count("%s") == len(oversample_params(V, 100, "risk", 80, 5))
    assert HYBRID_SEARCH_SQL.count("%s") == len(hybrid_params(V, "IV", 5))
    assert ADMITTED_SQL.count("%s") == len(filter_params("risk", 80))
    assert DIVERSE_SQL.count("%s") == len(diverse_params(V, 5))


def test_exact_differs_from_index_only_by_ignore_index() -> None:
    assert FILTERED_EXACT_SQL.replace(" IGNORE INDEX (embedding)", "") == FILTERED_INDEX_SQL


def test_absent_filters_are_bound_as_null() -> None:
    assert filter_params(None, None) == (None,) * 6
    assert filter_params("risk", None) == ("risk", "risk", None, None, None, None)
    assert filter_params(None, 80) == (None, None, 80, 80, None, None)
    assert filter_params(None, None, "Value at risk") == (None,) * 4 + ("Value at risk",) * 2


def test_parameter_order() -> None:
    assert filtered_params(V, "risk", 80, 5) == (V, "risk", "risk", 80, 80, None, None, 5)
    assert filtered_params(V, None, None, 5, "Yield curve") == (V, None, None, None, None,
                                                                "Yield curve", "Yield curve", 5)
    assert oversample_params(V, 100, None, 40, 5) == (V, 100, None, None, 40, 40, None, None, 5)
    assert hybrid_params(V, "IV", 3) == (V, "IV", "IV", 3)
    assert diverse_params(V, 5) == (V, DIVERSE_CANDIDATES, 5)


def test_diverse_needs_at_least_k_candidates() -> None:
    with pytest.raises(ValueError):
        diverse_params(V, 6, candidates=5)


def test_oversample_needs_at_least_k_candidates() -> None:
    with pytest.raises(ValueError):
        oversample_params(V, 4, "risk", None, 5)


def test_no_statement_rounds_the_sort_key() -> None:
    # ROUND() in ORDER BY switches the vector index off (FINDINGS.md, "Query traps")
    for sql in [VECTOR_SQL, FILTERED_INDEX_SQL, FILTERED_OVERSAMPLE_SQL, HYBRID_SEARCH_SQL,
                DIVERSE_SQL]:
        assert "ROUND" not in sql.upper()


def test_plan_reading() -> None:
    columns = ["id", "table", "type", "key", "Extra"]
    indexed = plan_rows(columns, [(1, "c", "index", "embedding", ""), (1, "a", "eq_ref", "PRIMARY", "")])
    scanned = plan_rows(columns, [(1, "c", "ALL", None, "Using filesort")])
    assert indexed[0]["key"] == "embedding"
    assert uses_vector_index(indexed)
    assert not uses_vector_index(scanned)
    assert not uses_vector_index(plan_rows(columns, [(1, "c", "ref", "embedding_text", "")]))
