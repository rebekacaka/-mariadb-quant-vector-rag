"""Unit tests for scripts.fetch_scale_corpus: no network."""

from scripts.fetch_scale_corpus import USER_AGENT, candidates


def test_candidates_are_ranked_by_how_many_articles_link_to_them() -> None:
    links = {"A": ["X", "Y", "X", "B"], "B": ["Y", "List of things", "A"]}
    assert candidates(links, {"A", "B"}, 5) == ["Y", "X"]


def test_the_user_agent_names_no_person() -> None:
    assert "github" not in USER_AGENT and "@" not in USER_AGENT
