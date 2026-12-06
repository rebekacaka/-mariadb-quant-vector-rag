"""Experiment: does a cascade delete break a vector index whatever its distance, or only with cosine?

``make deletes`` found that passages removed by ``ON DELETE CASCADE`` stay reachable in the HNSW
graph of our index (``M=6 DISTANCE=COSINE``): searches near them return too few rows or none. The
same bug was already reported to MariaDB as MDEV-41227 ("rows become unreachable through a cosine
vector index after ON DELETE CASCADE", confirmed, unresolved). Its reproduction says a euclidean
index is not affected. That matters for the explanation: if a cascade skipped the server's index
maintenance entirely (as it skips triggers), every vector index would be affected, whatever its
distance. This experiment tests that on our corpus, holding everything else fixed.

BGE vectors have unit length, so the euclidean and the cosine ranking of the passages are the same
and the exact top 10 is the same for both: only the index's distance differs.

For each distance (cosine, euclidean) and each condition, a fresh scratch build like
``quantrag.deletes``: ``articles_build`` and ``chunks_build`` created ``LIKE`` the real tables, the
vector index replaced by one with ``M=6`` and that distance, a foreign key ``ON DELETE CASCADE``
added, then filled. Conditions, on the passages of the 20 articles whose id is a multiple of 10:

- ``fresh``: no change, the reference for that distance;
- ``delete_direct``: ``DELETE FROM chunks_build`` for those articles, then the articles;
- ``delete_cascade``: ``DELETE FROM articles_build`` only; the foreign key removes the passages.

Then, at ``mhnsw_ef_search`` 20, one untimed warm-up pass and the 60 questions: recall@10 of the
indexed top 10 against the exact top 10 of the rows that remain (``IGNORE INDEX``, same distance
function), and how many questions got no row or fewer than 10 through the index. ``BUILDS``
builds per distance and condition, ``RUNS`` runs. The real tables are never modified.

Writes ``results/cascade_distance.csv`` (columns run, build, distance, condition, passages,
recall, empty, short), or ``results/cascade_distance_<run>.csv`` with a run name.

Usage: .venv/bin/python -m quantrag.cascade_distance [run_name]   (or: make cascade-distance)
"""

import csv
import os
import statistics
import sys
from typing import Any, Callable, Dict, List, Optional, Tuple

from pymysql.cursors import Cursor

from quantrag.db import connect
from quantrag.metrics import overlap_recall
from quantrag.queries import plan_rows, uses_vector_index
from quantrag.runs import results_path

BUILDS = 3
RUNS = 2
EF_SEARCH = 20
K = 10
EVERY = 10              # the changed articles: article_id a multiple of this (20 of 204), as in deletes

DROP_SQL = ["DROP TABLE IF EXISTS chunks_build", "DROP TABLE IF EXISTS articles_build"]
CREATE_SQL = ["CREATE TABLE articles_build LIKE articles",
              "CREATE TABLE chunks_build LIKE chunks",
              "ALTER TABLE chunks_build DROP INDEX embedding"]
FOREIGN_KEY_SQL = ("ALTER TABLE chunks_build ADD CONSTRAINT chunks_build_article FOREIGN KEY "
                   "(article_id) REFERENCES articles_build (article_id) ON DELETE CASCADE")
FILL_SQL = ["INSERT INTO articles_build SELECT * FROM articles",
            "INSERT INTO chunks_build SELECT * FROM chunks"]
DELETE_PASSAGES_SQL = "DELETE FROM chunks_build WHERE MOD(article_id, %s) = 0"
DELETE_ARTICLES_SQL = "DELETE FROM articles_build WHERE MOD(article_id, %s) = 0"
COUNT_SQL = "SELECT COUNT(*) FROM chunks_build"
SET_EF_SQL = "SET SESSION mhnsw_ef_search = %s"

# Per distance: the index to add, the search that can use it, and the exact search. The distance
# function in ORDER BY must match the index's DISTANCE, or MariaDB does not use the index at all
# (tests/test_cascade_distance.py checks this).
STATEMENTS: Dict[str, Tuple[str, str, str]] = {
    "cosine": (
        "ALTER TABLE chunks_build ADD VECTOR INDEX embedding (embedding) M=6 DISTANCE=COSINE",
        "SELECT chunk_id FROM chunks_build ORDER BY VEC_DISTANCE_COSINE(embedding, %s) LIMIT %s",
        "SELECT chunk_id FROM chunks_build IGNORE INDEX (embedding) "
        "ORDER BY VEC_DISTANCE_COSINE(embedding, %s) LIMIT %s"),
    "euclidean": (
        "ALTER TABLE chunks_build ADD VECTOR INDEX embedding (embedding) M=6 DISTANCE=EUCLIDEAN",
        "SELECT chunk_id FROM chunks_build ORDER BY VEC_DISTANCE_EUCLIDEAN(embedding, %s) LIMIT %s",
        "SELECT chunk_id FROM chunks_build IGNORE INDEX (embedding) "
        "ORDER BY VEC_DISTANCE_EUCLIDEAN(embedding, %s) LIMIT %s"),
}


def statements(distance: str) -> Tuple[str, str, str]:
    """(add index, indexed search, exact search) for a distance; KeyError for an unknown one."""
    return STATEMENTS[distance]


def delete_direct(cursor: Cursor) -> None:
    cursor.execute(DELETE_PASSAGES_SQL, (EVERY,))
    cursor.execute(DELETE_ARTICLES_SQL, (EVERY,))


def delete_cascade(cursor: Cursor) -> None:
    cursor.execute(DELETE_ARTICLES_SQL, (EVERY,))


CONDITIONS: Dict[str, Optional[Callable[[Cursor], None]]] = {
    "fresh": None, "delete_direct": delete_direct, "delete_cascade": delete_cascade}


def score(cursor: Cursor, vectors: List[bytes], indexed_sql: str,
          exact_sql: str) -> Dict[str, float]:
    """Recall@10 against the exact top 10 of the scratch table as it is now, and how many
    questions got no row, or fewer than 10, through the index."""
    recall: List[float] = []
    empty = short = 0
    for vector in vectors:
        cursor.execute(exact_sql, (vector, K))
        truth = [r[0] for r in cursor.fetchall()]
        cursor.execute(indexed_sql, (vector, K))
        found = [r[0] for r in cursor.fetchall()]
        recall.append(overlap_recall(found, truth))
        empty += not found
        short += len(found) < K
    return {"recall": statistics.mean(recall), "empty": empty, "short": short}


def build_change_score(distance: str, change: Optional[Callable[[Cursor], None]],
                       vectors: List[bytes]) -> Tuple[int, Dict[str, float]]:
    """One fresh scratch build with the given index distance and one change applied; returns the
    passages left and the scores."""
    add_index_sql, indexed_sql, exact_sql = statements(distance)
    conn = connect()
    cursor = conn.cursor()
    try:
        for sql in DROP_SQL + CREATE_SQL + [add_index_sql, FOREIGN_KEY_SQL] + FILL_SQL:
            cursor.execute(sql)
        conn.commit()
        if change is not None:
            change(cursor)
            conn.commit()
        cursor.execute(COUNT_SQL)
        count_row = cursor.fetchone()
        assert count_row is not None
        # the EXPLAIN keyword is fixed text in front of a fixed statement; values stay bound
        cursor.execute("EXPLAIN " + indexed_sql, (vectors[0], K))
        plan = plan_rows([d[0] for d in cursor.description or []], cursor.fetchall())
        if not uses_vector_index(plan):
            raise RuntimeError(f"the {distance} search does not use the vector index: {plan}")
        cursor.execute(SET_EF_SQL, (EF_SEARCH,))
        score(cursor, vectors, indexed_sql, exact_sql)     # warm-up pass, not recorded
        result = score(cursor, vectors, indexed_sql, exact_sql)
        conn.commit()
        return int(count_row[0]), result
    finally:
        conn.rollback()
        for sql in DROP_SQL:                               # never leave the scratch tables behind
            cursor.execute(sql)
        cursor.close()
        conn.close()


def main() -> None:
    # imported here so that the statements above can be unit-tested without PyTorch
    from quantrag.builds import load_questions
    from quantrag.embedding import load_model

    out_path = results_path("cascade_distance", sys.argv[1] if len(sys.argv) > 1 else None)
    vectors = [question[0] for question in load_questions(load_model())]

    results: List[Dict[str, Any]] = []
    for run in range(1, RUNS + 1):
        for build in range(1, BUILDS + 1):
            for distance in STATEMENTS:
                for name, change in CONDITIONS.items():
                    passages, scores = build_change_score(distance, change, vectors)
                    row = {"run": run, "build": build, "distance": distance, "condition": name,
                           "passages": passages, "recall": round(scores["recall"], 4),
                           "empty": int(scores["empty"]), "short": int(scores["short"])}
                    results.append(row)
                    print(row, flush=True)

    os.makedirs("results", exist_ok=True)
    with open(out_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)
    print("wrote", out_path)


if __name__ == "__main__":
    main()
