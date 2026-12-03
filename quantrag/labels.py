"""Decide which rows of ``data_quant/questions.csv`` are loaded, from the label review outcome.

During the label review (T-2) a team member checks every question by hand and records the outcome
in a ``review`` column: ``ok``, ``changed`` or ``removed``. Rows are marked, never deleted, so the
file keeps a record of every question that was ever asked and why it was dropped. This module
holds the one rule that turns that record into the evaluation set: a row marked ``removed`` is not
loaded; every other row is, including files written before the ``review`` column existed.

It has no database imports, so the rule is unit tested in ``tests/test_labels.py``.

Usage (as a library):
    from quantrag.labels import is_removed
    is_removed({"question": "...", "review": "removed"})   # True
"""

from typing import Dict, Optional

REMOVED = "removed"


def is_removed(row: Dict[str, Optional[str]]) -> bool:
    """True if the reviewer marked this CSV row ``removed`` (case and spaces ignored)."""
    # we chose to compare case-insensitively over an exact match because the column is typed by
    # hand in a spreadsheet, at the cost of also accepting "Removed" as a mark
    return (row.get("review") or "").strip().lower() == REMOVED
