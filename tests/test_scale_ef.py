"""Unit tests for quantrag.scale_ef: no database needed."""

from quantrag.scale_ef import TIE_TOLERANCE, distance_recall


def test_the_exact_list_scores_one() -> None:
    exact = [0.1, 0.2, 0.3]
    assert distance_recall(exact, exact, 3) == 1.0


def test_a_different_row_at_the_same_distance_counts() -> None:
    assert distance_recall([0.1, 0.2, 0.3], [0.1, 0.2, 0.3 - TIE_TOLERANCE / 2], 3) == 1.0


def test_a_farther_row_does_not_count() -> None:
    assert distance_recall([0.1, 0.2, 0.5], [0.1, 0.2, 0.3], 3) == 2 / 3


def test_a_short_result_counts_its_missing_rows() -> None:
    assert distance_recall([0.1], [0.1, 0.2, 0.3], 3) == 1 / 3


def test_only_the_first_k_rows_are_scored() -> None:
    assert distance_recall([0.1, 0.2, 0.9], [0.1, 0.2, 0.3], 2) == 1.0
