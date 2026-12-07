"""Unit tests for the pure logic and statements of quantrag.scale: no database needed."""

import numpy as np
import pytest

from quantrag import queries, scale
from quantrag.scale import (CACHES, COPIES, FILTERED_EXACT_SQL, FILTERED_INDEX_SQL, FILTERED_OVERSAMPLE_SQL,
                            FILTERS, NOISE, PLAIN_EXACT_SQL, PLAIN_INDEX_SQL, filter_values, grow,
                            mean_recall, short_share)


def unit_rows(n: int, d: int = 384) -> np.ndarray:
    v = np.random.default_rng(1).normal(size=(n, d))
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def test_grow_keeps_the_originals_first() -> None:
    vectors = unit_rows(4)
    grown = grow(vectors, 3, np.random.default_rng(2))
    assert grown.shape == (12, 384) and grown.dtype == np.dtype("<f4")
    assert np.allclose(grown[:4], vectors, atol=1e-6)


def test_grown_copies_are_unit_vectors_near_their_original() -> None:
    vectors = unit_rows(50)
    grown = grow(vectors, 2, np.random.default_rng(3))
    assert np.allclose(np.linalg.norm(grown, axis=1), 1.0, atol=1e-5)
    similarity = np.sum(grown[50:] * vectors, axis=1)
    assert abs(float(similarity.mean()) - 1 / np.sqrt(1 + NOISE ** 2)) < 0.02


def test_grow_with_one_copy_adds_nothing_and_zero_is_refused() -> None:
    vectors = unit_rows(3)
    assert grow(vectors, 1, np.random.default_rng(4)).shape == (3, 384)
    with pytest.raises(ValueError):
        grow(vectors, 0, np.random.default_rng(4))


def test_the_same_seed_gives_the_same_rows() -> None:
    vectors = unit_rows(5)
    a = grow(vectors, 3, np.random.default_rng(9))
    b = grow(vectors, 3, np.random.default_rng(9))
    assert np.array_equal(a, b)


def test_short_share_and_mean_recall() -> None:
    assert short_share([[1, 2, 3], [1]], 3) == 0.5
    assert short_share([], 3) == 0.0
    assert mean_recall([[1, 2], [3]], [[1, 2], [3, 4]]) == pytest.approx(0.75)


@pytest.mark.parametrize("name", sorted(FILTERS))
def test_filter_values_fill_the_three_predicates(name: str) -> None:
    values = filter_values(FILTERS[name])
    assert len(values) == 6 and values[0] == values[1] and values[2] == values[3]
    assert sum(v is not None for v in values) == 2          # exactly one filter is active


def test_placeholders_match_the_parameters() -> None:
    assert PLAIN_INDEX_SQL.count("%s") == 2 and PLAIN_EXACT_SQL.count("%s") == 2
    # vector, six filter values, k
    assert FILTERED_INDEX_SQL.count("%s") == 8 and FILTERED_EXACT_SQL.count("%s") == 8
    # vector, candidates, six filter values, k
    assert FILTERED_OVERSAMPLE_SQL.count("%s") == 9


def test_only_the_exact_statements_ignore_the_index() -> None:
    assert "IGNORE INDEX (embedding)" in PLAIN_EXACT_SQL
    assert "IGNORE INDEX (embedding)" in FILTERED_EXACT_SQL
    for sql in (PLAIN_INDEX_SQL, FILTERED_INDEX_SQL, FILTERED_OVERSAMPLE_SQL):
        assert "IGNORE INDEX" not in sql


def test_the_default_cache_and_our_size_come_first() -> None:
    assert list(CACHES.values())[0] is None
    assert COPIES[0] == 1


def test_the_scratch_statements_filter_exactly_as_the_project_statements() -> None:
    # quantrag.scale writes the filtered statements out again for its scratch table (identifiers
    # cannot be bound); this keeps the predicates from drifting away from quantrag.queries
    def predicates(sql: str) -> str:
        where = sql[sql.index("WHERE (%s IS NULL"):sql.index("ORDER BY", sql.index("WHERE (%s IS NULL"))]
        return " ".join(where.split())

    assert predicates(scale.FILTERED_INDEX_SQL) == predicates(queries.FILTERED_INDEX_SQL)
    assert predicates(scale.FILTERED_EXACT_SQL) == predicates(queries.FILTERED_EXACT_SQL)
    assert predicates(scale.FILTERED_OVERSAMPLE_SQL) == predicates(queries.FILTERED_OVERSAMPLE_SQL)
