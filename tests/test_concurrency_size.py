"""Unit tests for quantrag.concurrency_size: no database needed."""

import pytest

from quantrag.concurrency_size import CONDITIONS, offsets


def test_offsets_are_distinct_and_inside_the_table() -> None:
    positions = offsets(30, 10)
    assert positions == [0, 3, 6, 9, 12, 15, 18, 21, 24, 27]
    assert max(offsets(5103, 10)) < 5103 and len(set(offsets(5103, 10))) == 10


def test_too_small_a_table_is_refused() -> None:
    with pytest.raises(ValueError):
        offsets(5, 10)


def test_there_is_a_control_without_a_reader() -> None:
    assert CONDITIONS["alone"] == (None, False, False)
