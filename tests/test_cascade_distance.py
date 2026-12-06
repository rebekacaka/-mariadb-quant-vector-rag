"""Unit tests for the statements and settings of quantrag.cascade_distance: no database needed."""

import pytest

from quantrag.cascade_distance import ADD_INDEX_SQL, SETTINGS, SIZES, STATEMENTS, statements

COMBINATIONS = [(distance, m) for distance in sorted(STATEMENTS) for m in sorted({m for m, _ in SETTINGS})]


@pytest.mark.parametrize("distance,m", COMBINATIONS)
def test_search_uses_the_same_distance_as_the_index(distance: str, m: int) -> None:
    # a VEC_DISTANCE function that differs from the index's DISTANCE makes MariaDB skip the index
    add_index, indexed, exact = statements(distance, m)
    function = f"VEC_DISTANCE_{distance.upper()}("
    assert f"DISTANCE={distance.upper()}" in add_index
    assert function in indexed and function in exact
    assert f" M={m} " in add_index


@pytest.mark.parametrize("distance,m", COMBINATIONS)
def test_only_the_exact_search_ignores_the_index(distance: str, m: int) -> None:
    _, indexed, exact = statements(distance, m)
    assert "IGNORE INDEX (embedding)" in exact
    assert "IGNORE INDEX" not in indexed


@pytest.mark.parametrize("distance", sorted(STATEMENTS))
def test_values_are_bound_parameters(distance: str) -> None:
    indexed, exact = STATEMENTS[distance]
    assert indexed.count("%s") == 2 and exact.count("%s") == 2


def test_every_setting_has_an_index_and_a_size() -> None:
    for m, size in SETTINGS:
        assert size in SIZES
        for distance in STATEMENTS:
            assert (distance, m) in ADD_INDEX_SQL


def test_our_index_is_the_first_setting() -> None:
    assert SETTINGS[0] == (6, "full")


def test_the_small_table_contains_a_deleted_article() -> None:
    # the delete removes articles whose id is a multiple of 10, so the small range must hold one
    first, last = SIZES["small"]
    assert any(article_id % 10 == 0 for article_id in range(first, last + 1))


def test_an_unknown_distance_or_m_is_refused() -> None:
    with pytest.raises(KeyError):
        statements("manhattan", 6)
    with pytest.raises(KeyError):
        statements("cosine", 32)
