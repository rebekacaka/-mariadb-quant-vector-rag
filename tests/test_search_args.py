"""Unit tests for ``quantrag.search_args``: the search command line, without a database.

Usage: .venv/bin/python -m pytest tests/test_search_args.py -v
"""

from typing import List

import pytest

from quantrag.search_args import parse_args


def usage_error(argv: List[str]) -> int:
    with pytest.raises(SystemExit) as exc:
        parse_args(argv)
    return int(exc.value.code or 0)


def test_defaults() -> None:
    args = parse_args(["what", "is", "value", "at", "risk"])
    assert args.question == "what is value at risk"
    assert (args.k, args.mode, args.strategy) == (5, "vector", "auto")
    assert args.category is None and args.min_words is None
    assert not args.filtered and not args.explain


def test_all_flags() -> None:
    args = parse_args(["--k", "10", "--category", "risk", "--min-words", "80",
                       "--strategy", "oversample", "--explain", "expected shortfall"])
    assert args.k == 10
    assert args.category == "risk" and args.min_words == 80
    assert args.strategy == "oversample" and args.explain and args.filtered


def test_one_filter_is_enough_to_be_filtered() -> None:
    assert parse_args(["--min-words", "0", "q"]).filtered
    assert parse_args(["--category", "macro", "q"]).filtered


def test_hybrid_mode() -> None:
    assert parse_args(["--mode", "hybrid", "IV"]).mode == "hybrid"


def test_empty_question_is_a_usage_error() -> None:
    assert usage_error([]) == 2
    assert usage_error(["   "]) == 2
    assert usage_error(["--category", "risk"]) == 2


@pytest.mark.parametrize("k", ["0", "101", "-1", "five"])
def test_bad_k_is_refused(k: str) -> None:
    assert usage_error(["--k", k, "q"]) == 2


def test_negative_min_words_is_refused() -> None:
    assert usage_error(["--min-words", "-5", "q"]) == 2


def test_unknown_mode_and_strategy_are_refused() -> None:
    assert usage_error(["--mode", "fuzzy", "q"]) == 2
    assert usage_error(["--strategy", "fast", "q"]) == 2


def test_diverse_mode() -> None:
    args = parse_args(["--mode", "diverse", "--k", "10", "IV"])
    assert args.mode == "diverse" and args.k == 10


def test_diverse_refuses_filters_and_k_above_its_candidates() -> None:
    assert usage_error(["--mode", "diverse", "--category", "risk", "q"]) == 2
    assert usage_error(["--mode", "diverse", "--k", "51", "q"]) == 2


def test_linked_from_is_a_filter() -> None:
    args = parse_args(["--linked-from", "Value at risk", "tail", "loss"])
    assert args.linked_from == "Value at risk" and args.filtered
    assert usage_error(["--mode", "diverse", "--linked-from", "Value at risk", "q"]) == 2


def test_hybrid_with_a_filter_is_refused() -> None:
    assert usage_error(["--mode", "hybrid", "--category", "risk", "q"]) == 2
    assert usage_error(["--mode", "hybrid", "--min-words", "80", "q"]) == 2
