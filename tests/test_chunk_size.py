"""Unit tests for the pure logic of quantrag.chunk_size: no database or model needed."""

from typing import Any, Dict, List

import pytest

from quantrag.chunk_size import (BASELINE, VARIANTS, add_overlap, score_question, summarise,
                                 variant_chunks)
from quantrag.ingest import MAX_WORDS


def chunk(title: str, section: str, body: str) -> Dict[str, str]:
    return {"title": title, "section": section, "text": f"{title} > {section}\n\n{body}"}


def test_baseline_is_the_project_chunking() -> None:
    assert VARIANTS[BASELINE] == (MAX_WORDS, 0)


def test_no_overlap_leaves_passages_unchanged() -> None:
    chunks = [chunk("A", "S", "one two three"), chunk("A", "S", "four five")]
    assert add_overlap(chunks, 0) == chunks


def test_overlap_carries_the_last_words_within_a_section() -> None:
    chunks = [chunk("A", "S", "one two three"), chunk("A", "S", "four five")]
    result = add_overlap(chunks, 2)
    assert result[0] == chunks[0]
    assert result[1]["text"] == "A > S\n\ntwo three\n\nfour five"


def test_overlap_does_not_cross_sections_or_articles() -> None:
    chunks = [chunk("A", "S", "one two"), chunk("A", "T", "three"), chunk("B", "T", "four")]
    assert add_overlap(chunks, 5) == chunks


def test_overlap_uses_the_original_previous_passage() -> None:
    # the third passage gets the end of the second passage's own body, not of its prefixed text
    chunks = [chunk("A", "S", "a b"), chunk("A", "S", "c d"), chunk("A", "S", "e")]
    assert add_overlap(chunks, 2)[2]["text"] == "A > S\n\nc d\n\ne"


def test_variant_chunks_keep_every_title() -> None:
    text = "First paragraph here.\n\n== History ==\nSecond paragraph."
    passages = variant_chunks([("Alpha", text)], 200, 0)
    assert [title for title, _ in passages] == ["Alpha", "Alpha"]
    assert passages[1][1].startswith("Alpha > History")


def test_smaller_passages_give_more_of_them() -> None:
    text = "\n\n".join(" ".join(["word"] * 60) for _ in range(6))
    assert len(variant_chunks([("A", text)], 100, 0)) > len(variant_chunks([("A", text)], 400, 0))


def test_score_question_finds_positions_and_recall() -> None:
    found = [(1, 7), (2, 3), (3, 9)]
    truth = [(1, 7), (4, 3), (3, 9)]
    scores = score_question(found, truth, correct_id=3, rival_id=7)
    assert scores["correct_pos"] == 2 and scores["rival_pos"] == 1
    assert scores["verdict"] == "confused"
    # the exact list has the correct article at 2 and the rival at 1 as well
    assert scores["exact_correct_pos"] == 2 and scores["exact_verdict"] == "confused"
    assert scores["recall"] == pytest.approx(2 / 3, abs=1e-4)


def test_score_question_without_rival() -> None:
    scores = score_question([(1, 5)], [(1, 5)], correct_id=5, rival_id=None)
    assert scores["verdict"] == "found" and scores["rival_pos"] is None


def test_summarise_counts_fixed_and_broken_against_the_baseline() -> None:
    def row(qid: int, pos: Any) -> Dict[str, Any]:
        return {"question_id": qid, "correct_pos": pos, "verdict": "found" if pos else "missed",
                "exact_correct_pos": pos, "exact_verdict": "found" if pos else "missed",
                "recall": 1.0}
    baseline: List[Dict[str, Any]] = [row(1, 1), row(2, None), row(3, None)]
    variant: List[Dict[str, Any]] = [row(1, None), row(2, 2), row(3, 1)]
    s = summarise(variant, baseline)
    assert s["fixed"] == 2 and s["broke"] == 1
    assert s["hit5"] == pytest.approx(2 / 3, abs=1e-4)
    assert s["hit1"] == pytest.approx(1 / 3, abs=1e-4)
    assert s["found"] == 2 and s["missed"] == 1


def test_summarise_scores_the_exact_list_with_a_prefix() -> None:
    def row(qid: int, pos: Any, exact_pos: Any) -> Dict[str, Any]:
        return {"question_id": qid, "correct_pos": pos, "verdict": "found" if pos else "missed",
                "exact_correct_pos": exact_pos,
                "exact_verdict": "found" if exact_pos else "missed", "recall": 1.0}
    baseline = [row(1, 1, 1), row(2, None, None)]
    variant = [row(1, 1, None), row(2, None, 3)]
    s = summarise(variant, baseline, "exact_")
    assert s["exact_fixed"] == 1 and s["exact_broke"] == 1 and s["exact_hit5"] == 0.5
    assert "recall10" not in s and "hit5" not in s
