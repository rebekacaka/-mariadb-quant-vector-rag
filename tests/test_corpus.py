"""Unit tests for ``quantrag.corpus``: reading the title list and its theme headings.

``corpus_titles.txt`` groups titles under theme lines such as ``# risk (27)``; every title below
such a line belongs to that theme, which becomes ``articles.category``.

Usage: .venv/bin/python -m pytest tests/test_corpus.py -v
"""

from pathlib import Path

from quantrag.corpus import load_categories, load_titles

SAMPLE = "# risk (2)\nValue at risk\nExpected shortfall\n\n# macro (1)\nYield curve\n"


def test_titles_under_a_theme_line_get_that_theme(tmp_path: Path) -> None:
    path = tmp_path / "titles.txt"
    path.write_text(SAMPLE, encoding="utf-8")
    assert load_categories(str(path)) == {"Value at risk": "risk", "Expected shortfall": "risk",
                                          "Yield curve": "macro"}


def test_title_list_skips_theme_lines_and_blanks(tmp_path: Path) -> None:
    path = tmp_path / "titles.txt"
    path.write_text(SAMPLE, encoding="utf-8")
    assert load_titles(str(path)) == ["Value at risk", "Expected shortfall", "Yield curve"]
