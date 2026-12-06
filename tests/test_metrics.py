"""Unit tests for ``quantrag.metrics``: one test per rule of ``first_position`` and ``verdict``.

These rules decide every found / confused / missed verdict in the atlas, so a change to them
changes the project's headline table. They need no database and no model.

Usage: make test
       .venv/bin/python -m pytest tests/test_metrics.py -v
"""

import statistics

import pytest

from quantrag.metrics import (bootstrap_interval, first_position, one_per_article, overlap_recall,
                              sign_test, spread, verdict)


# make sure positions are 1-based and stop at the first occurrence
def test_first_position_starts_at_one() -> None:
    assert first_position([7, 8, 7], 7) == 1


def test_first_position_missing_article() -> None:
    assert first_position([7, 8], 99) is None


# rival at rank 1 beats correct at rank 2 inside top 5 -> confused
def test_rival_ahead_is_confused() -> None:
    assert verdict(correct_pos=2, rival_pos=1) == "confused"


def test_correct_ahead_is_found() -> None:
    assert verdict(correct_pos=1, rival_pos=3) == "found"


# rank 6 is past the default k=5 window so it counts as missed
def test_outside_top_five_is_missed() -> None:
    assert verdict(correct_pos=6, rival_pos=None) == "missed"


def test_rival_outside_top_five_is_missed() -> None:
    assert verdict(correct_pos=None, rival_pos=9) == "missed"


def test_overlap_recall() -> None:
    assert overlap_recall([1, 2, 3, 4, 5], [5, 4, 3, 2, 1]) == 1.0
    assert overlap_recall([1, 2, 9], [1, 2, 3, 4, 5]) == 0.4      # short result is penalised
    assert overlap_recall([], [1, 2]) == 0.0
    assert overlap_recall([7], []) == 1.0


def test_spread() -> None:
    s = spread([0.9, 1.0, 0.8])
    assert s["mean"] == pytest.approx(0.9)
    assert s["sd"] == pytest.approx(0.1)
    assert (s["min"], s["max"]) == (0.8, 1.0)
    assert spread([0.5])["sd"] == 0.0


def test_spread_of_nothing_is_an_error() -> None:
    with pytest.raises(ValueError):
        spread([])


def test_one_per_article_keeps_each_article_at_its_best_rank() -> None:
    assert one_per_article([3, 3, 7, 3, 1, 7]) == [3, 7, 1]
    assert one_per_article([]) == []


def test_sign_test() -> None:
    assert sign_test(0, 0) == 1.0
    assert sign_test(1, 1) == 1.0
    assert sign_test(5, 0) == pytest.approx(2 / 32)        # 2 x (1/2)^5
    assert sign_test(0, 5) == sign_test(5, 0)               # two-sided, symmetric
    assert sign_test(8, 2) == pytest.approx(2 * 56 / 1024)  # P(X <= 2), n = 10
    with pytest.raises(ValueError):
        sign_test(-1, 2)


# the same value everywhere leaves nothing to resample: the interval is that value
def test_bootstrap_interval_of_constant_values() -> None:
    assert bootstrap_interval([0.5] * 20, statistics.mean, resamples=200) == (0.5, 0.5)


# the interval surrounds the estimate and stays inside the range of the data
def test_bootstrap_interval_contains_the_mean() -> None:
    values = [0.0, 1.0] * 30
    low, high = bootstrap_interval(values, statistics.mean, resamples=2000)
    assert 0.0 <= low < statistics.mean(values) < high <= 1.0


# a fixed seed gives the same interval twice, so results/intervals.csv is reproducible
def test_bootstrap_interval_is_repeatable() -> None:
    values = [float(i) for i in range(30)]
    assert (bootstrap_interval(values, statistics.median, resamples=500, seed=7)
            == bootstrap_interval(values, statistics.median, resamples=500, seed=7))


# more data on the same distribution gives a narrower interval
def test_bootstrap_interval_narrows_with_more_data() -> None:
    small = bootstrap_interval([0.0, 1.0] * 10, statistics.mean, resamples=2000)
    large = bootstrap_interval([0.0, 1.0] * 100, statistics.mean, resamples=2000)
    assert large[1] - large[0] < small[1] - small[0]


@pytest.mark.parametrize("values, level, resamples", [([], 0.95, 10), ([1.0], 1.0, 10),
                                                      ([1.0], 0.95, 0)])
def test_bootstrap_interval_rejects_bad_input(values: list, level: float, resamples: int) -> None:
    with pytest.raises(ValueError):
        bootstrap_interval(values, statistics.mean, resamples=resamples, level=level)
