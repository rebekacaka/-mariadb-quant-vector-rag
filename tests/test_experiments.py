"""Unit tests for the logic of the experiment modules behind the headline figures, with a fake
cursor that records statements and returns canned rows: no database, no model."""

from typing import Any, List, Optional, Sequence, Tuple

from quantrag import atlas, builds, deletes, diversity, evaluate, filters


class FakeCursor:
    def __init__(self, answers: Optional[List[Sequence[Tuple[Any, ...]]]] = None) -> None:
        self.answers = list(answers or [])
        self.executed: List[Tuple[str, Any]] = []
        self.connection = self
        self.commits = 0

    def execute(self, sql: str, params: Any = None) -> None:
        self.executed.append((sql, params))

    def fetchall(self) -> Sequence[Tuple[Any, ...]]:
        return self.answers.pop(0)

    def fetchone(self) -> Optional[Tuple[Any, ...]]:
        return self.answers.pop(0)[0]

    def commit(self) -> None:
        self.commits += 1


def test_filter_strategies_start_with_the_exact_ground_truth() -> None:
    chosen = filters.strategies(default_ef=20)
    assert chosen[0][0] == "exact"
    assert {s[0] for s in chosen} == {"exact", "index", "oversample"}
    # ef_search is raised only where the candidates would not fit the default
    assert all(s[3] is None or s[3] > 20 for s in chosen)


def test_filter_parameters_match_the_placeholders() -> None:
    flt: filters.Filter = ("category=risk", "risk", None, None)
    for strategy in filters.strategies(default_ef=20):
        assert len(filters.params_for(strategy, b"v", flt)) == strategy[1].count("%s")


def test_atlas_reads_the_article_column_of_each_search() -> None:
    assert atlas.vector_articles(FakeCursor([[(1, 7), (2, 9)]]), b"v", "q") == [7, 9]  # type: ignore[arg-type]
    assert atlas.hybrid_articles(FakeCursor([[(7,), (9,)]]), b"v", "q") == [7, 9]  # type: ignore[arg-type]


def test_diversity_maps_chunks_to_their_articles() -> None:
    rows = [("t", "s", 0.1, "x", 11), ("t", "s", 0.2, "x", 12)]
    found = diversity.article_list(FakeCursor([rows]), "SQL", (), {11: 3, 12: 4})  # type: ignore[arg-type]
    assert found == [3, 4]


def test_evaluation_scores_recall_hits_and_the_rival_margin() -> None:
    exact = [(i, 1) for i in range(1, 11)]
    indexed = [(1, 5), (2, 8)] + [(i, 1) for i in range(23, 31)]
    cursor = FakeCursor([exact, indexed, [(0.2,)], [(0.1,)]])
    out = evaluate.evaluate_question(cursor, b"v", correct_id=8, rival_id=5)  # type: ignore[arg-type]
    assert (out["recall"], out["hit1"], out["hit5"]) == (0.2, 0, 1)
    assert out["margin"] < 0                       # the rival is nearer than the right article


def test_build_scoring_counts_the_correct_article() -> None:
    cursor = FakeCursor([[(1, 8), (2, 3)]])
    out = builds.score(cursor, [(b"v", 8, [1, 2])])  # type: ignore[arg-type]
    assert (out["recall"], out["hit1"], out["hit5"]) == (1.0, 1.0, 1.0)


def test_only_the_cascade_condition_deletes_articles_without_their_passages_first() -> None:
    direct, cascade = FakeCursor(), FakeCursor()
    deletes.delete_direct(direct)                    # type: ignore[arg-type]
    deletes.delete_cascade(cascade)                  # type: ignore[arg-type]
    assert [sql for sql, _ in direct.executed] == [deletes.DELETE_PASSAGES_SQL, deletes.DELETE_ARTICLES_SQL]
    assert [sql for sql, _ in cascade.executed] == [deletes.DELETE_ARTICLES_SQL]
