"""Unit tests for ``quantrag.links.corpus_edges``: which links become rows of ``article_links``.

Usage: .venv/bin/python -m pytest tests/test_links.py -v
"""

from quantrag.links import corpus_edges

CORPUS = ["Value at risk", "Expected shortfall", "Yield curve"]


def test_keeps_only_links_between_corpus_articles() -> None:
    links = {"Value at risk": ["Expected shortfall", "Normal distribution", "Yield curve"]}
    assert corpus_edges(links, CORPUS) == [("Value at risk", "Expected shortfall"),
                                          ("Value at risk", "Yield curve")]


def test_drops_self_links_and_duplicates() -> None:
    links = {"Yield curve": ["Yield curve", "Value at risk", "Value at risk"]}
    assert corpus_edges(links, CORPUS) == [("Yield curve", "Value at risk")]


def test_ignores_sources_outside_the_corpus() -> None:
    assert corpus_edges({"Bond (finance)": ["Yield curve"]}, CORPUS) == []
