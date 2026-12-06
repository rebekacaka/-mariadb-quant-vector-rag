"""Experiment: the same vector index, two statement shapes, two different searches.

Both statements below take the 10 passages nearest to a question, and ``EXPLAIN`` shows both
reading ``chunks`` through the vector index (``key = embedding``):

- ``chunks`` alone: ``SELECT ... FROM chunks ORDER BY VEC_DISTANCE_COSINE(embedding, ?) LIMIT 10``
  (``quantrag.evaluate.INDEXED_SQL``);
- with a join: ``chunks c JOIN articles a ... ORDER BY distance LIMIT 10``
  (``quantrag.queries.FILTERED_INDEX_SQL`` with no filter bound).

Yet they do not return the same rows. We noticed it while testing filtered search (FINDINGS.md, "Query traps"):
the join form matched the exact scan for every question. This script measures both shapes against
the exact top 10 (``IGNORE INDEX``) at several ``mhnsw_ef_search`` values, which shows whether the
setting governs each search, and what the join costs in time. Our explanation (not verified in
the server source) is that the ``LIMIT`` is pushed down to the index only when ``chunks`` is the
only table, and that without it the graph search is not cut off at ``ef_search``.

Per run and ``mhnsw_ef_search`` value: one untimed warm-up pass per shape, then a timed pass over
the 60 questions; recall@10 against the exact top 10 and the median query time. ``RUNS`` runs.

Writes ``results/join_path.csv`` (columns run, ef_search, shape, recall, median_ms), or
``results/join_path_<run>.csv`` with a run name, and prints each row.

Usage: .venv/bin/python -m quantrag.join_path [run_name]   (or: make join-path)
"""

import csv
import os
import statistics
import sys
import time
from typing import Any, Callable, Dict, List, Tuple

from pymysql.cursors import Cursor

from quantrag.db import connect
from quantrag.embedding import embed, load_model, to_vector_text
from quantrag.evaluate import EXACT_SQL, INDEXED_SQL, K
from quantrag.metrics import overlap_recall
from quantrag.queries import FILTERED_INDEX_SQL, filtered_params
from quantrag.runs import results_path
from quantrag.search import QUERY_PREFIX

RUNS = 2
EF_VALUES = [1, 5, 10, 20, 40]
SET_EF_SQL = "SET SESSION mhnsw_ef_search = %s"

# a shape returns (sql, params) for a binary query vector, and the column holding chunk_id
Shape = Tuple[str, Callable[[bytes], Tuple[str, Tuple[Any, ...]]], int]
SHAPES: List[Shape] = [
    ("chunks only", lambda v: (INDEXED_SQL, (v, K)), 0),
    ("join articles", lambda v: (FILTERED_INDEX_SQL, filtered_params(v, None, None, K)), 4),
]


def timed_ids(cursor: Cursor, shape: Shape, vector: bytes) -> Tuple[List[int], float]:
    _name, build, column = shape
    sql, params = build(vector)
    start = time.perf_counter()
    cursor.execute(sql, params)
    rows = cursor.fetchall()
    return [row[column] for row in rows], (time.perf_counter() - start) * 1000


def main() -> None:
    out_path = results_path("join_path", sys.argv[1] if len(sys.argv) > 1 else None)
    model = load_model()
    conn = connect()
    cursor = conn.cursor()

    cursor.execute("SELECT question_text FROM questions ORDER BY question_id")
    texts = [QUERY_PREFIX + row[0] for row in cursor.fetchall()]
    vectors: List[bytes] = []
    truth: List[List[int]] = []
    for values in embed(model, texts):
        cursor.execute("SELECT VEC_FromText(%s)", (to_vector_text(values),))
        row = cursor.fetchone()
        assert row is not None
        vectors.append(row[0])                              # convert once, to a binary VECTOR
        cursor.execute(EXACT_SQL, (row[0], K))
        truth.append([r[0] for r in cursor.fetchall()])

    results: List[Dict[str, Any]] = []
    for run in range(1, RUNS + 1):
        for ef in EF_VALUES:
            cursor.execute(SET_EF_SQL, (ef,))
            for shape in SHAPES:
                for v in vectors:
                    timed_ids(cursor, shape, v)             # warm-up pass, not recorded
                measured = [timed_ids(cursor, shape, v) for v in vectors]
                row_out = {
                    "run": run, "ef_search": ef, "shape": shape[0],
                    "recall": round(statistics.mean(
                        overlap_recall(ids, t) for (ids, _ms), t in zip(measured, truth)), 4),
                    "median_ms": round(statistics.median(ms for _ids, ms in measured), 3),
                }
                results.append(row_out)
                print(row_out)
    cursor.execute("SET SESSION mhnsw_ef_search = DEFAULT")
    cursor.close()
    conn.close()

    os.makedirs("results", exist_ok=True)
    with open(out_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)
    print("wrote", out_path)


if __name__ == "__main__":
    main()
