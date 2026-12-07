"""Measure how accurate and how fast the vector index is, on the ground-truth questions.

For each question in the ``questions`` table (loaded by ``quantrag.load_questions``):

- exact top 10 (``EXACT_SQL``): ``IGNORE INDEX (embedding)`` forces a full scan that compares the
  question with every chunk. This is the true answer, the baseline.
- indexed top 10 (``INDEXED_SQL``): the same query through the HNSW vector index, which is
  approximate: faster, but it can miss true neighbours.

and from them:

- recall@10: the share of the exact top 10 the index also returned (how accurate the index is);
- hit@1, hit@5: is the correct article first, or in the top 5 (how good the retrieval is);
- margin: best rival-chunk distance minus best correct-chunk distance; negative means the rival
  article is closer to the question than the right one;
- exact_ms, index_ms: time of the SQL query alone, not of embedding the question.

Choices that keep the comparison fair:

- each question vector is converted once to MariaDB's binary format and sent as bytes. Sending
  text with ``VEC_FromText(?)`` inside ORDER BY made the exact scan about 100 times slower;
- one untimed warm-up pass runs first, so caches are filled before anything is timed;
- latency is a median, which one slow query cannot move.

Writes ``results/<run_name>.csv`` (one row per question) and prints recall, hit@1, hit@5 and
median times per category and for all questions. Run it at least twice under different names to
show that the numbers repeat.

Usage: .venv/bin/python -m quantrag.evaluate <run_name>
"""

import csv
import os
import statistics
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

from pymysql.cursors import Cursor

from quantrag.db import connect_or_exit
from quantrag.embedding import embed, load_model, to_vector_text
from quantrag.runs import check_run_name, results_path
from quantrag.search import QUERY_PREFIX

K = 10
ORDER = "ORDER BY VEC_DISTANCE_COSINE(embedding, %s) LIMIT %s"
INDEXED_SQL = "SELECT chunk_id, article_id FROM chunks " + ORDER
# IGNORE INDEX forces MariaDB to skip the HNSW index and do an exact brute-force scan
#this is neded baseline to check how many of the true top 10 chunks the approximate index finds
EXACT_SQL = "SELECT chunk_id, article_id FROM chunks IGNORE INDEX (embedding) " + ORDER
BEST_SQL = ("SELECT MIN(VEC_DISTANCE_COSINE(embedding, %s)) "
            "FROM chunks WHERE article_id = %s")


def timed_query(cursor: Cursor, sql: str, params: Tuple[Any, ...]) -> Tuple[Sequence[Tuple[Any, ...]], float]:
    start = time.perf_counter()
    cursor.execute(sql, params)
    rows = cursor.fetchall()
    elapsed_ms = (time.perf_counter() - start) * 1000  # convert seconds to milliseconds
    return rows, elapsed_ms


def best_distance(cursor: Cursor, vector: bytes, article_id: int) -> float:
    cursor.execute(BEST_SQL, (vector, article_id))
    row = cursor.fetchone()
    assert row is not None
    return row[0]


# compares the HNSW index results against the exact full-scan top K for one question
# also computes the distance margin whenever the question has a rival article
def evaluate_question(cursor: Cursor, vector: bytes, correct_id: int,
                      rival_id: Optional[int]) -> Dict[str, Any]:
    exact, exact_ms = timed_query(cursor, EXACT_SQL, (vector, K))
    indexed, index_ms = timed_query(cursor, INDEXED_SQL, (vector, K))

    exact_ids = set()
    for row in exact:
        exact_ids.add(row[0])

    indexed_ids = set()
    articles = []
    for row in indexed:
        indexed_ids.add(row[0])
        articles.append(row[1])

    overlap = exact_ids & indexed_ids

    margin = None
    if rival_id is not None:
        correct = best_distance(cursor, vector, correct_id)
        rival = best_distance(cursor, vector, rival_id)
        margin = rival - correct  # negative means the rival article ended up closer than the right one

    return {
        "recall": len(overlap) / K,
        "hit1": int(articles[0] == correct_id),
        "hit5": int(correct_id in articles[:5]),
        "margin": margin,
        "exact_ms": exact_ms,
        "index_ms": index_ms,
    }


def summarise(name: str, results: List[Dict[str, Any]]) -> None:
    recalls = []
    hit1s = []
    hit5s = []
    index_times = []
    exact_times = []

    for r in results:
        recalls.append(r["recall"])
        hit1s.append(r["hit1"])
        hit5s.append(r["hit5"])
        index_times.append(r["index_ms"])
        exact_times.append(r["exact_ms"])

    avg_recall = statistics.mean(recalls)
    avg_hit1 = statistics.mean(hit1s)
    avg_hit5 = statistics.mean(hit5s)
    med_index = statistics.median(index_times)
    med_exact = statistics.median(exact_times)

    print(f"{name:13} n={len(results):2} recall={avg_recall:.3f} "
          f"hit1={avg_hit1:.3f} hit5={avg_hit5:.3f} "
          f"index_ms={med_index:.1f} exact_ms={med_exact:.1f}")


def main() -> None:
    if len(sys.argv) < 2:
        print("usage: python -m quantrag.evaluate <run_name>", file=sys.stderr)
        sys.exit(2)

    # the run name becomes a file name, so refuse unsafe names before the slow model load
    out_path = results_path(check_run_name(sys.argv[1]))
    model = load_model()
    conn = connect_or_exit()
    cursor = conn.cursor()

    cursor.execute("SELECT question_text, category, correct_article_id, rival_article_id "
                   "FROM questions ORDER BY question_id")
    questions = cursor.fetchall()

    # embed all questions in one batch with the BGE retrieval prefix
    prefixed_texts = []
    for q in questions:
        prefixed_texts.append(QUERY_PREFIX + q[0])

    raw_vectors = embed(model, prefixed_texts)
    vectors = []
    for v in raw_vectors:
        cursor.execute("SELECT VEC_FromText(%s)", (to_vector_text(v),))
        row = cursor.fetchone()
        assert row is not None
        vectors.append(row[0])   # convert once, to a binary VECTOR

    # run one warm-up pass first so MariaDB buffer pool and index pages are cached before timing
    for vector in vectors:
        evaluate_question(cursor, vector, questions[0][2], None)

    results = []
    for (text, category, correct_id, rival_id), vector in zip(questions, vectors):
        metrics = evaluate_question(cursor, vector, correct_id, rival_id)
        row = {
            "question": text,
            "category": category,
            "recall": metrics["recall"],
            "hit1": metrics["hit1"],
            "hit5": metrics["hit5"],
            "margin": metrics["margin"],
            "exact_ms": metrics["exact_ms"],
            "index_ms": metrics["index_ms"],
        }
        results.append(row)

    cursor.close()
    conn.close()

    os.makedirs("results", exist_ok=True)
    with open(out_path, "w", encoding="utf-8", newline="") as f:
        fieldnames = ["question", "category", "recall", "hit1", "hit5", "margin", "exact_ms", "index_ms"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)

    # collect and print stats per category, then overall
    categories = sorted({r["category"] for r in results})
    for category in categories:
        cat_results = []
        for r in results:
            if r["category"] == category:
                cat_results.append(r)
        summarise(category, cat_results)

    summarise("ALL", results)


if __name__ == "__main__":
    main()