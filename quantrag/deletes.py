"""Experiment: what deleting and updating passages does to the vector index.

A corpus is not loaded once and left alone: articles are removed and passages re-embedded. MariaDB
keeps the HNSW graph up to date row by row, so this measures, on the full corpus, whether a search
through the index still finds the true nearest passages after such changes, and whether the
index's storage shrinks again.

We found while writing the two-session tests (``tests/test_db.py``) that a passage removed by
``ON DELETE CASCADE`` from ``articles`` is handled differently from one removed by a ``DELETE`` on
``chunks`` itself. The cascade is carried out inside InnoDB, while the vector index is kept by the
server above the storage engine (the same reason triggers do not fire on cascades), so a cascade
is a condition of its own here.

Each condition is a fresh build, made like ``quantrag.builds``: on a new connection, the scratch
tables ``articles_build`` and ``chunks_build`` are created ``LIKE`` the real ones, given a foreign
key ``ON DELETE CASCADE`` between them (``LIKE`` copies no foreign keys), and filled from
``articles`` and ``chunks``. Then one change is applied to the passages of the 20 articles whose id
is a multiple of 10 (about a tenth of the corpus; fixed before the first measured run):

- ``fresh``: no change, the reference.
- ``delete_direct``: ``DELETE FROM chunks_build`` for those articles, then the articles.
- ``delete_cascade``: ``DELETE FROM articles_build`` only; the foreign key removes the passages.
- ``cascade_forced``: as ``delete_cascade``, then ``ALTER TABLE ... FORCE``, which rebuilds the
  table.
- ``cascade_rebuilt``: as ``delete_cascade``, then the vector index dropped and added again.
- ``delete_reinsert``: the passages deleted directly and inserted again: the same rows as
  ``fresh``, through a graph that has seen deletions.
- ``update_and_back``: the passages' vectors set to one other passage's vector, then set back:
  again the same rows as ``fresh``.

After the change, for ``mhnsw_ef_search`` 20 and 40, one untimed warm-up pass, then the 60
questions: recall@10 of the indexed top 10 against the exact top 10 of the rows that remain
(``IGNORE INDEX``), the number of questions for which the index returned no row at all, and the
number for which it returned fewer than 10. The HNSW tablespace is measured after the change.
``BUILDS`` builds per condition per run, ``RUNS`` runs. The real tables are never modified, and the
scratch tables are dropped at the end.

Writes ``results/deletes.csv`` (columns run, build, condition, ef_search, passages, recall, empty,
short, index_bytes), or ``results/deletes_<run>.csv`` with a run name, and prints each row.

Usage: .venv/bin/python -m quantrag.deletes [run_name]   (or: make deletes)
"""

import csv
import os
import statistics
import sys
from typing import Any, Callable, Dict, List, Optional, Tuple

from pymysql.cursors import Cursor

from quantrag.builds import SET_EF_SQL, hnsw_bytes, load_questions
from quantrag.db import connect
from quantrag.embedding import load_model
from quantrag.evaluate import K
from quantrag.metrics import overlap_recall
from quantrag.runs import results_path

BUILDS = 5
RUNS = 2
EF_VALUES = [20, 40]
EVERY = 10              # the changed articles: article_id a multiple of this (20 of 204)

DROP_SQL = ["DROP TABLE IF EXISTS chunks_build", "DROP TABLE IF EXISTS articles_build"]
CREATE_SQL = ["CREATE TABLE articles_build LIKE articles",
              "CREATE TABLE chunks_build LIKE chunks",
              "ALTER TABLE chunks_build ADD CONSTRAINT chunks_build_article FOREIGN KEY (article_id) "
              "REFERENCES articles_build (article_id) ON DELETE CASCADE"]
FILL_SQL = ["INSERT INTO articles_build SELECT * FROM articles",
            "INSERT INTO chunks_build SELECT * FROM chunks"]
DELETE_PASSAGES_SQL = "DELETE FROM chunks_build WHERE MOD(article_id, %s) = 0"
DELETE_ARTICLES_SQL = "DELETE FROM articles_build WHERE MOD(article_id, %s) = 0"
REINSERT_SQL = "INSERT INTO chunks_build SELECT * FROM chunks WHERE MOD(article_id, %s) = 0"
OTHER_VECTOR_SQL = "SELECT embedding FROM chunks WHERE MOD(article_id, %s) <> 0 ORDER BY chunk_id LIMIT 1"
UPDATE_TO_SQL = "UPDATE chunks_build SET embedding = %s WHERE MOD(article_id, %s) = 0"
UPDATE_BACK_SQL = ("UPDATE chunks_build b JOIN chunks c ON c.chunk_id = b.chunk_id "
                   "SET b.embedding = c.embedding WHERE MOD(b.article_id, %s) = 0")
FORCE_SQL = "ALTER TABLE chunks_build FORCE"
REBUILD_INDEX_SQL = ["ALTER TABLE chunks_build DROP INDEX embedding",
                     "ALTER TABLE chunks_build ADD VECTOR INDEX embedding (embedding) M=6 DISTANCE=COSINE"]
COUNT_SQL = "SELECT COUNT(*) FROM chunks_build"
INDEXED_SQL = ("SELECT chunk_id FROM chunks_build "
               "ORDER BY VEC_DISTANCE_COSINE(embedding, %s) LIMIT %s")
EXACT_SQL = ("SELECT chunk_id FROM chunks_build IGNORE INDEX (embedding) "
             "ORDER BY VEC_DISTANCE_COSINE(embedding, %s) LIMIT %s")


def delete_direct(cursor: Cursor) -> None:
    cursor.execute(DELETE_PASSAGES_SQL, (EVERY,))
    cursor.execute(DELETE_ARTICLES_SQL, (EVERY,))


def delete_cascade(cursor: Cursor) -> None:
    cursor.execute(DELETE_ARTICLES_SQL, (EVERY,))


def cascade_forced(cursor: Cursor) -> None:
    delete_cascade(cursor)
    cursor.connection.commit()
    cursor.execute(FORCE_SQL)


def cascade_rebuilt(cursor: Cursor) -> None:
    delete_cascade(cursor)
    cursor.connection.commit()
    for sql in REBUILD_INDEX_SQL:
        cursor.execute(sql)


def delete_reinsert(cursor: Cursor) -> None:
    cursor.execute(DELETE_PASSAGES_SQL, (EVERY,))
    cursor.connection.commit()
    cursor.execute(REINSERT_SQL, (EVERY,))


def update_and_back(cursor: Cursor) -> None:
    cursor.execute(OTHER_VECTOR_SQL, (EVERY,))
    row = cursor.fetchone()
    assert row is not None
    cursor.execute(UPDATE_TO_SQL, (row[0], EVERY))
    cursor.connection.commit()
    cursor.execute(UPDATE_BACK_SQL, (EVERY,))


CONDITIONS: Dict[str, Optional[Callable[[Cursor], None]]] = {
    "fresh": None, "delete_direct": delete_direct, "delete_cascade": delete_cascade,
    "cascade_forced": cascade_forced, "cascade_rebuilt": cascade_rebuilt, "delete_reinsert": delete_reinsert,
    "update_and_back": update_and_back}


def score(cursor: Cursor, vectors: List[bytes]) -> Dict[str, float]:
    """Recall@10 against the exact top 10 of the scratch table as it is now, and how many
    questions got no row, or fewer than 10, through the index."""
    recall: List[float] = []
    empty = short = 0
    for vector in vectors:
        cursor.execute(EXACT_SQL, (vector, K))
        truth = [r[0] for r in cursor.fetchall()]
        cursor.execute(INDEXED_SQL, (vector, K))
        found = [r[0] for r in cursor.fetchall()]
        recall.append(overlap_recall(found, truth))
        empty += not found
        short += len(found) < K
    return {"recall": statistics.mean(recall), "empty": empty, "short": short}


def build_change_score(change: Optional[Callable[[Cursor], None]],
                       vectors: List[bytes]) -> Tuple[int, int, Dict[int, Dict[str, float]]]:
    """One fresh scratch build with one change applied; returns the passages left, the HNSW
    tablespace size in bytes after the change, and the scores per ef_search."""
    conn = connect()
    cursor = conn.cursor()
    try:
        for sql in DROP_SQL + CREATE_SQL + FILL_SQL:
            cursor.execute(sql)
        conn.commit()
        if change is not None:
            change(cursor)
            conn.commit()
        cursor.execute(COUNT_SQL)
        count_row = cursor.fetchone()
        assert count_row is not None
        index_bytes = hnsw_bytes()
        scores: Dict[int, Dict[str, float]] = {}
        for ef in EF_VALUES:
            cursor.execute(SET_EF_SQL, (ef,))
            score(cursor, vectors)                         # warm-up pass, not recorded
            scores[ef] = score(cursor, vectors)
            conn.commit()
        return int(count_row[0]), index_bytes, scores
    finally:
        conn.rollback()
        for sql in DROP_SQL:                               # never leave the scratch tables behind
            cursor.execute(sql)
        cursor.close()
        conn.close()


def main() -> None:
    run_name: Optional[str] = sys.argv[1] if len(sys.argv) > 1 else None
    out_path = results_path("deletes", run_name)
    vectors = [question[0] for question in load_questions(load_model())]

    results: List[Dict[str, Any]] = []
    for run in range(1, RUNS + 1):
        for build in range(1, BUILDS + 1):
            for name, change in CONDITIONS.items():
                passages, index_bytes, scores = build_change_score(change, vectors)
                for ef in EF_VALUES:
                    row = {"run": run, "build": build, "condition": name, "ef_search": ef,
                           "passages": passages, "recall": round(scores[ef]["recall"], 4),
                           "empty": int(scores[ef]["empty"]), "short": int(scores[ef]["short"]),
                           "index_bytes": index_bytes}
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
