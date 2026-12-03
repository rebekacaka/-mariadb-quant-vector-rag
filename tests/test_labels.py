"""Unit tests for ``quantrag.labels``: which reviewed question rows are skipped.

Usage: .venv/bin/python -m pytest tests/test_labels.py -v
"""

from quantrag.labels import is_removed


def test_removed_row_is_skipped() -> None:
    assert is_removed({"question": "q", "review": "removed"})


def test_hand_typed_variants_are_skipped() -> None:
    assert is_removed({"review": " Removed "})
    assert is_removed({"review": "REMOVED"})


def test_kept_rows_are_loaded() -> None:
    for outcome in ["ok", "changed", ""]:
        assert not is_removed({"review": outcome})


def test_file_without_review_column_loads_every_row() -> None:
    assert not is_removed({"question": "q", "category": "definition"})


def test_empty_cell_read_as_none_loads_the_row() -> None:
    # csv.DictReader gives None for a missing trailing cell
    assert not is_removed({"question": "q", "review": None})
