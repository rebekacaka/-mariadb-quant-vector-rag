"""Experiment E-13: how much does the result of a vector search depend on the index build?

MariaDB builds its HNSW vector index as rows are inserted, linking each new vector into a layered
graph. Two loads of exactly the same rows can produce different graphs, and an approximate search
through them can then return different neighbours. We found this by accident (finding F22):
adding an ordinary index rebuilt the table and recall@10 moved from 0.905 to 0.978. Every reader
who runs ``make setup`` builds a graph of their own, so a recall figure from our machine is one
sample, not a property of the feature.

How a build is made here: a scratch table ``chunks_build`` is created with ``CREATE TABLE ...
LIKE chunks`` (same columns, same ``VECTOR INDEX ... M=6 DISTANCE=COSINE``) and filled with
``INSERT INTO chunks_build SELECT * FROM chunks``, over a new connection for each build. That is the
same insert path as loading the data. We chose this over ``ALTER TABLE chunks FORCE``, because 20
FORCE rebuilds in one session gave the identical graph every time (they do not sample the
variation readers see), at the cost of reading every row once more per build. The real ``chunks``
table is never modified, and ``chunks_build`` is dropped at the end.

After each build, for ``mhnsw_ef_search`` 10, 20 and 40, one untimed warm-up pass, then the 60
questions are scored like ``quantrag.evaluate``: recall@10 of the indexed top 10 against the
exact top 10 (computed once on ``chunks`` with the index off), and hit@1 / hit@5 of the correct
article. ``BUILDS`` builds per run, ``RUNS`` runs.

Writes ``results/builds.csv`` (columns run, build, ef_search, recall, hit1, hit5, load_s), or
``results/builds_<run>.csv`` with a run name, and prints the mean, standard deviation, minimum and
maximum across all builds for each ef_search.

Usage: .venv/bin/python -m quantrag.builds [run_name]   (or: make builds)
"""

import csv
import os
import statistics
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

from pymysql.cursors import Cursor

from quantrag.db import connect
from quantrag.embedding import embed, load_model, to_vector_text
from quantrag.evaluate import EXACT_SQL, K
from quantrag.metrics import overlap_recall, spread
from quantrag.runs import results_path
from quantrag.search import QUERY_PREFIX

BUILDS = 10
RUNS = 2
EF_VALUES = [10, 20, 40]

DROP_BUILD_SQL = "DROP TABLE IF EXISTS chunks_build"
CREATE_BUILD_SQL = "CREATE TABLE chunks_build LIKE chunks"
FILL_BUILD_SQL = "INSERT INTO chunks_build SELECT * FROM chunks"
BUILD_INDEXED_SQL = ("SELECT chunk_id, article_id FROM chunks_build "
                     "ORDER BY VEC_DISTANCE_COSINE(embedding, %s) LIMIT %s")
SET_EF_SQL = "SET SESSION mhnsw_ef_search = %s"
QUESTIONS_SQL = "SELECT question_text, correct_article_id FROM questions ORDER BY question_id"

# (binary query vector, correct article id, exact top-10 chunk ids)
Question = Tuple[bytes, int, List[int]]


def score(cursor: Cursor, questions: List[Question]) -> Dict[str, float]:
    recall: List[float] = []
    hit1: List[float] = []
    hit5: List[float] = []
    for vector, correct, truth in questions:
        cursor.execute(BUILD_INDEXED_SQL, (vector, K))
        rows = cursor.fetchall()
        articles = [row[1] for row in rows]
        recall.append(overlap_recall([row[0] for row in rows], truth))
        hit1.append(1.0 if articles[:1] == [correct] else 0.0)
        hit5.append(1.0 if correct in articles[:5] else 0.0)
    return {"recall": statistics.mean(recall), "hit1": statistics.mean(hit1),
            "hit5": statistics.mean(hit5)}


def build_and_score(questions: List[Question]) -> Tuple[float, Dict[int, Dict[str, float]]]:
    """One fresh build on a new connection; returns the load time and the scores per ef."""
    conn = connect()
    cursor = conn.cursor()
    try:
        cursor.execute(DROP_BUILD_SQL)
        cursor.execute(CREATE_BUILD_SQL)
        start = time.perf_counter()
        cursor.execute(FILL_BUILD_SQL)
        conn.commit()
        load_s = time.perf_counter() - start
        scores: Dict[int, Dict[str, float]] = {}
        for ef in EF_VALUES:
            cursor.execute(SET_EF_SQL, (ef,))
            score(cursor, questions)                       # warm-up pass, not recorded
            scores[ef] = score(cursor, questions)
        return load_s, scores
    finally:
        cursor.execute(DROP_BUILD_SQL)                     # never leave the scratch table behind
        cursor.close()
        conn.close()


def main() -> None:
    run_name: Optional[str] = sys.argv[1] if len(sys.argv) > 1 else None
    out_path = results_path("builds", run_name)
    model = load_model()

    conn = connect()
    cursor = conn.cursor()
    cursor.execute(QUESTIONS_SQL)
    rows = cursor.fetchall()
    questions: List[Question] = []
    for (text, correct), values in zip(rows, embed(model, [QUERY_PREFIX + r[0] for r in rows])):
        cursor.execute("SELECT VEC_FromText(%s)", (to_vector_text(values),))
        vec_row = cursor.fetchone()
        assert vec_row is not None
        vector = vec_row[0]                                # convert once, to a binary VECTOR
        cursor.execute(EXACT_SQL, (vector, K))
        questions.append((vector, correct, [r[0] for r in cursor.fetchall()]))
    cursor.close()
    conn.close()

    results: List[Dict[str, Any]] = []
    for run in range(1, RUNS + 1):
        for build in range(1, BUILDS + 1):
            load_s, scores = build_and_score(questions)
            for ef in EF_VALUES:
                row = {"run": run, "build": build, "ef_search": ef,
                       "recall": round(scores[ef]["recall"], 4),
                       "hit1": round(scores[ef]["hit1"], 4),
                       "hit5": round(scores[ef]["hit5"], 4), "load_s": round(load_s, 3)}
                results.append(row)
                print(row)

    os.makedirs("results", exist_ok=True)
    with open(out_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)

    print(f"across {RUNS * BUILDS} builds:")
    for ef in EF_VALUES:
        for name in ("recall", "hit1", "hit5"):
            s = spread([r[name] for r in results if r["ef_search"] == ef])
            print(f"  ef={ef:3} {name:6} mean={s['mean']:.3f} sd={s['sd']:.3f} "
                  f"min={s['min']:.3f} max={s['max']:.3f}")
    print("wrote", out_path)


if __name__ == "__main__":
    main()
