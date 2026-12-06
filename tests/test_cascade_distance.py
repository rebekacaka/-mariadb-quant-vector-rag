"""Unit tests for the statements of quantrag.cascade_distance: no database needed."""

import pytest

from quantrag.cascade_distance import STATEMENTS, statements


@pytest.mark.parametrize("distance", sorted(STATEMENTS))
def test_search_uses_the_same_distance_as_the_index(distance: str) -> None:
    # a VEC_DISTANCE function that differs from the index's DISTANCE makes MariaDB skip the index
    add_index, indexed, exact = statements(distance)
    function = f"VEC_DISTANCE_{distance.upper()}("
    assert f"DISTANCE={distance.upper()}" in add_index
    assert function in indexed and function in exact
    assert "M=6" in add_index


@pytest.mark.parametrize("distance", sorted(STATEMENTS))
def test_only_the_exact_search_ignores_the_index(distance: str) -> None:
    _, indexed, exact = statements(distance)
    assert "IGNORE INDEX (embedding)" in exact
    assert "IGNORE INDEX" not in indexed


@pytest.mark.parametrize("distance", sorted(STATEMENTS))
def test_values_are_bound_parameters(distance: str) -> None:
    _, indexed, exact = statements(distance)
    assert indexed.count("%s") == 2 and exact.count("%s") == 2


def test_an_unknown_distance_is_refused() -> None:
    with pytest.raises(KeyError):
        statements("manhattan")
