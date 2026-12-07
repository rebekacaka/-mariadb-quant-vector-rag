"""Unit tests for scripts.headline_builds: no database needed."""

from scripts.headline_builds import measures


def test_measures_count_fixed_broken_and_worst_recall() -> None:
    atlas = [{"method": m, "question_id": q, "verdict": v} for m, q, v in [
        ("vector", "1", "missed"), ("vector", "2", "found"),
        ("hybrid", "1", "found"), ("hybrid", "2", "confused")]]
    evaluation = [{"recall": "1.0", "index_ms": "1", "exact_ms": "9"}]
    filters = [{"strategy": "index", "recall": "0.9"}, {"strategy": "index", "recall": "1.0"},
               {"strategy": "oversample", "recall": "0.1"}]
    diversity = [{"method": "plain", "run": "1", "verdict": "found"},
                 {"method": "diverse", "run": "1", "verdict": "missed"}]
    out = measures(evaluation, atlas, filters, diversity)
    assert (out["hybrid_fixed"], out["hybrid_broke"]) == (1, 1)
    assert out["filtered_index_worst_recall5"] == 0.9
    assert out["filtered_oversample_worst_recall5"] == 0.1
    assert (out["plain_found"], out["diverse_found"]) == (1, 0)
