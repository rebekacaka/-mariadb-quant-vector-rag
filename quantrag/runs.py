"""Name the results file of an experiment run, and refuse run names that are not safe file names.

Every experiment (``quantrag.evaluate``, ``quantrag.atlas``, ``quantrag.sweep``) writes one CSV
file to ``results/``. A run name lets the same experiment be repeated without overwriting the
committed numbers: ``make atlas NAME=run2`` writes ``results/atlas_run2.csv`` next to
``results/atlas.csv``, and ``make reproduce`` writes ``*_repro.csv`` files that can be compared with
the committed ones. Repeated runs are what let the README report variation instead of one number.

The run name comes from the command line and becomes part of a file path, so it is checked here:
only letters, digits, ``_`` and ``-`` are accepted. A name such as ``../README`` is refused instead
of overwriting a file outside ``results/``.

This module has no database imports, so its logic is unit tested in ``tests/test_runs.py``.

Usage (as a library):
    from quantrag.runs import results_path
    results_path("atlas", "run2")   # 'results/atlas_run2.csv'
"""

import re
from typing import Optional

RESULTS_DIR = "results"

# we chose a whitelist over stripping bad characters because a silently changed name would write
# to a file the user did not ask for, at the cost of refusing some harmless names (e.g. "run.2")
RUN_NAME_PATTERN = re.compile(r"[A-Za-z0-9_-]{1,64}")


def check_run_name(name: str) -> str:
    """Return ``name`` if it is a safe run name, otherwise raise ``ValueError``."""
    if not RUN_NAME_PATTERN.fullmatch(name):
        raise ValueError(f"invalid run name {name!r}: use 1-64 letters, digits, '_' or '-'")
    return name


def results_path(stem: str, run_name: Optional[str] = None) -> str:
    """Path of the CSV file for experiment ``stem``: ``results/<stem>.csv`` without a run name,
    ``results/<stem>_<run_name>.csv`` with one."""
    if run_name is None or run_name == "":
        return f"{RESULTS_DIR}/{stem}.csv"
    return f"{RESULTS_DIR}/{stem}_{check_run_name(run_name)}.csv"
