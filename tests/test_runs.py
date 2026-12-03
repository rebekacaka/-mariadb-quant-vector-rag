"""Unit tests for ``quantrag.runs``: results file names and run name validation.

Usage: .venv/bin/python -m pytest tests/test_runs.py -v
"""

import pytest

from quantrag.runs import check_run_name, results_path


def test_no_run_name_gives_the_default_file() -> None:
    assert results_path("atlas") == "results/atlas.csv"
    assert results_path("sweep", "") == "results/sweep.csv"


def test_run_name_is_appended() -> None:
    assert results_path("atlas", "run2") == "results/atlas_run2.csv"
    assert results_path("sweep", "repro") == "results/sweep_repro.csv"


def test_safe_names_are_accepted() -> None:
    for name in ["run1", "repro", "fresh-clone", "M_6", "a" * 64]:
        assert check_run_name(name) == name


@pytest.mark.parametrize("name", ["../README", "a/b", "run 2", "run.2", "", "a" * 65, "x;rm"])
def test_unsafe_names_are_refused(name: str) -> None:
    with pytest.raises(ValueError):
        check_run_name(name)


def test_unsafe_name_is_refused_in_a_path() -> None:
    with pytest.raises(ValueError):
        results_path("atlas", "../../etc/passwd")
