"""Unit tests for ``quantrag.chunking``.

Each test pins one behaviour of the chunker. Three of them are regression tests for problems
found in the real corpus: formula residue, a heading that swallowed its paragraph, and a
paragraph wrapped in heading marks that broke ingest. They need no database and no model.

Usage: make test
       .venv/bin/python -m pytest tests/test_chunking.py -v
"""

from quantrag.chunking import (chunk_article, clean_formulas, make_chunks, sectioned_paragraphs,
                               split_long_paragraphs)
from quantrag.embedding import to_vector_text


# 3 short lines in a row from broken Wikipedia math get collapsed into [formula]
def test_formula_residue_becomes_marker() -> None:
    text = "Hello world\n(\nt\n)\nGoodbye now"
    assert clean_formulas(text) == "Hello world\n[formula]\nGoodbye now"


def test_heading_does_not_swallow_its_paragraph() -> None:
    assert sectioned_paragraphs("== History ==\nIt began.") == [("History", "It began.")]


# regression test for the Wikipedia article that had a full paragraph wrapped in === marks
def test_over_long_heading_is_kept_as_text() -> None:
    long_text = "word " * 100
    result = sectioned_paragraphs("=== " + long_text + "===")
    assert result[0][0] == "Introduction"
    assert "word" in result[0][1]


# "a b c" (3 words) + "d e f" (3 words) exceeds max_words=5, so it splits into 2 chunks
def test_chunks_respect_word_limit() -> None:
    assert len(make_chunks(["a b c", "d e f", "g"], 5)) == 2


def test_reference_sections_are_skipped() -> None:
    text = "Real text here.\n\n== References ==\nA cited book."
    chunks = chunk_article("Title", text, 200)
    assert len(chunks) == 1
    assert "cited book" not in chunks[0]["text"]

# one or two short lines are not a formula, but they still end the paragraph (finding F1's fix)
def test_short_run_keeps_a_paragraph_break() -> None:
    assert clean_formulas("First line\nx\nSecond line") == "First line\n\nSecond line"


# a heading that comes back later in the article starts a new group (finding F6)
def test_reappearing_heading_is_a_separate_group() -> None:
    text = "== A ==\nOne.\n\n== B ==\nTwo.\n\n== A ==\nThree."
    sections = [chunk["section"] for chunk in chunk_article("T", text, 200)]
    assert sections == ["A", "B", "A"]


def test_long_paragraph_is_split_at_sentence_ends() -> None:
    sentence = " ".join(["word"] * 49) + "."             # 50 words
    paragraph = " ".join([sentence] * 5)                 # 250 words
    pieces = split_long_paragraphs([paragraph, "short one"], 200)
    assert len(pieces) == 6
    assert all(piece.endswith(".") for piece in pieces[:5])
    assert pieces[-1] == "short one"


def test_chunk_text_starts_with_title_and_section() -> None:
    chunk = chunk_article("Value at risk", "== Definition ==\nA loss quantile.", 200)[0]
    assert chunk["text"].startswith("Value at risk > Definition\n\n")


def test_vector_text_format() -> None:
    assert to_vector_text([1, 2.5, -0.25]) == "[1.0,2.5,-0.25]"
