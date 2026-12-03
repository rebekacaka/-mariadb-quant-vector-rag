"""Experiment E-8: which ways of writing a vector search silently lose the HNSW index, and what a
query vector passed as text costs.

MariaDB uses the vector index for ``ORDER BY <distance> LIMIT n`` only when the sort key is a
distance the index can answer. A query that is written slightly differently still returns correct
rows, just by comparing every row and sorting (``type = ALL``, ``Using filesort``), so the mistake
is easy to miss. Part 1 runs ``EXPLAIN`` on one statement per way of writing it, all on ``chunks``
alone with the same bound query vector, and records whether the plan uses the index
(``key = embedding``):

- the bare cosine distance (the reference), the generic ``VEC_DISTANCE`` (which takes the
  index's own metric), and the cosine distance with its two arguments swapped;
- the distance rounded in the sort key, the Euclidean distance on a cosine index, a similarity
  ``1 - distance`` sorted descending, the farthest rows first (``DESC``), and no ``LIMIT``.

Part 2 times the exact search (``IGNORE INDEX``) and the index search for the first
``TIMED_QUESTIONS`` questions with the query vector bound two ways: as text inside
``VEC_FromText(%s)`` in the statement, or converted once beforehand and bound as binary. One untimed
warm-up pass, then a timed pass; median per question; ``RUNS`` runs.

Writes ``results/traps.csv`` (columns run, part, shape, vector_index_used, median_ms; part 1 rows
have no time, part 2 rows no plan flag), or ``results/traps_<run>.csv`` with a run name.

Usage: .venv/bin/python -m quantrag.traps [run_name]   (or: make traps)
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
from quantrag.queries import plan_rows, uses_vector_index
from quantrag.runs import results_path
from quantrag.search import QUERY_PREFIX

RUNS = 2
K = 10
TIMED_QUESTIONS = 10

# part 1: (shape, statement); every statement binds (vector, k) or only the vector
PLAN_SHAPES: List[Tuple[str, str, bool]] = [
    ("cosine distance (reference)",
     "SELECT chunk_id FROM chunks ORDER BY VEC_DISTANCE_COSINE(embedding, %s) LIMIT %s", True),
    ("VEC_DISTANCE, the index's own metric",
     "SELECT chunk_id FROM chunks ORDER BY VEC_DISTANCE(embedding, %s) LIMIT %s", True),
    ("cosine, arguments swapped",
     "SELECT chunk_id FROM chunks ORDER BY VEC_DISTANCE_COSINE(%s, embedding) LIMIT %s", True),
    ("ROUND() in the sort key",
     "SELECT chunk_id FROM chunks ORDER BY ROUND(VEC_DISTANCE_COSINE(embedding, %s), 3) LIMIT %s", True),
    ("Euclidean distance on a cosine index",
     "SELECT chunk_id FROM chunks ORDER BY VEC_DISTANCE_EUCLIDEAN(embedding, %s) LIMIT %s", True),
    ("similarity 1 - distance, DESC",
     "SELECT chunk_id FROM chunks ORDER BY 1 - VEC_DISTANCE_COSINE(embedding, %s) DESC LIMIT %s", True),
    ("farthest first (DESC)",
     "SELECT chunk_id FROM chunks ORDER BY VEC_DISTANCE_COSINE(embedding, %s) DESC LIMIT %s", True),
    ("no LIMIT",
     "SELECT chunk_id FROM chunks ORDER BY VEC_DISTANCE_COSINE(embedding, %s)", False),
]

# part 2: the same two searches with the vector bound as text (converted in the statement) or binary
EXACT_TEXT_SQL = ("SELECT chunk_id FROM chunks IGNORE INDEX (embedding) "
                  "ORDER BY VEC_DISTANCE_COSINE(embedding, VEC_FromText(%s)) LIMIT %s")
EXACT_BINARY_SQL = ("SELECT chunk_id FROM chunks IGNORE INDEX (embedding) "
                    "ORDER BY VEC_DISTANCE_COSINE(embedding, %s) LIMIT %s")
INDEX_TEXT_SQL = ("SELECT chunk_id FROM chunks "
                  "ORDER BY VEC_DISTANCE_COSINE(embedding, VEC_FromText(%s)) LIMIT %s")
INDEX_BINARY_SQL = "SELECT chunk_id FROM chunks ORDER BY VEC_DISTANCE_COSINE(embedding, %s) LIMIT %s"
TIMED_SHAPES: List[Tuple[str, str, bool]] = [
    ("exact, vector as text in VEC_FromText", EXACT_TEXT_SQL, True),
    ("exact, vector converted once (binary)", EXACT_BINARY_SQL, False),
    ("index, vector as text in VEC_FromText", INDEX_TEXT_SQL, True),
    ("index, vector converted once (binary)", INDEX_BINARY_SQL, False),
]


def plan_uses_index(cursor: Cursor, sql: str, params: Tuple[Any, ...]) -> bool:
    # fixed keyword in front of a fixed statement; the values stay bound parameters
    cursor.execute("EXPLAIN " + sql, params)
    columns = [d[0] for d in cursor.description or []]
    return uses_vector_index(plan_rows(columns, cursor.fetchall()))


def timed_median(cursor: Cursor, sql: str, params: List[Tuple[Any, ...]]) -> float:
    for p in params:                         # warm-up pass, not timed
        cursor.execute(sql, p)
        cursor.fetchall()
    times: List[float] = []
    for p in params:
        start = time.perf_counter()
        cursor.execute(sql, p)
        cursor.fetchall()
        times.append((time.perf_counter() - start) * 1000)
    return statistics.median(times)


def main() -> None:
    out_path = results_path("traps", sys.argv[1] if len(sys.argv) > 1 else None)
    model = load_model()
    conn = connect()
    cursor = conn.cursor()
    cursor.execute("SELECT question_text FROM questions ORDER BY question_id LIMIT %s",
                   (TIMED_QUESTIONS,))
    texts = [to_vector_text(v) for v in embed(model, [QUERY_PREFIX + r[0] for r in cursor.fetchall()])]
    binaries: List[bytes] = []
    for text in texts:
        cursor.execute("SELECT VEC_FromText(%s)", (text,))
        row = cursor.fetchone()
        assert row is not None
        binaries.append(row[0])

    results: List[Dict[str, Optional[Any]]] = []
    for run in range(1, RUNS + 1):
        for shape, sql, takes_k in PLAN_SHAPES:
            params = (binaries[0], K) if takes_k else (binaries[0],)
            results.append({"run": run, "part": "plan", "shape": shape,
                            "vector_index_used": plan_uses_index(cursor, sql, params),
                            "median_ms": None})
        for shape, sql, as_text in TIMED_SHAPES:
            vectors: List[Any] = list(texts) if as_text else list(binaries)
            ms = timed_median(cursor, sql, [(v, K) for v in vectors])
            results.append({"run": run, "part": "time", "shape": shape,
                            "vector_index_used": None, "median_ms": round(ms, 3)})
        for row_out in results[-(len(PLAN_SHAPES) + len(TIMED_SHAPES)):]:
            print(row_out)
    cursor.close()
    conn.close()

    os.makedirs("results", exist_ok=True)
    with open(out_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["run", "part", "shape", "vector_index_used", "median_ms"])
        writer.writeheader()
        writer.writerows(results)
    print("wrote", out_path)


if __name__ == "__main__":
    main()
