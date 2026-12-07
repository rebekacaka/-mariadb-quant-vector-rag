"""Unit tests for quantrag.scale_real: no database needed."""

from quantrag.scale_real import SIZES, sizes_for


def test_all_wanted_sizes_and_everything_available() -> None:
    assert sizes_for(40000, SIZES) == SIZES + [40000]


def test_sizes_that_do_not_fit_are_replaced_by_what_there_is() -> None:
    assert sizes_for(20000, SIZES) == [5103, 10206, 20000]
    assert sizes_for(25515, SIZES) == SIZES
