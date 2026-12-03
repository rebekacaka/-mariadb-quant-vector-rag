"""Experiment: why a join makes the vector search exact, and why converting in ORDER BY is slow.

Two results elsewhere in this project had only an explanation we had not checked:

- ``make join-path``: with ``chunks JOIN articles``, the search through the vector index returns
  the exact top 10 at every ``mhnsw_ef_search``, and takes about ten times longer than the search
  on ``chunks`` alone. Our explanation was that without a ``LIMIT`` pushed down to the index, the
  graph search is not cut off at ``ef_search``.
- ``make traps``: with ``VEC_FromText(?)`` inside ``ORDER BY``, the exact scan is about 100 times
  slower than with a vector converted once. Our explanation was that the text is converted again
  for every row compared.

Both can be tested from inside MariaDB, without the server source:

- ``join_width``: ``ANALYZE`` both shapes for the 60 questions at ``mhnsw_ef_search`` from 20 up to
  beyond the number of rows (5,103). If the join searches the graph as widely as the table, the
  single-table search should reach the join's time and its exact recall only as ``ef_search``
  approaches the table size, while the join stays the same throughout. ``ANALYZE`` also gives the
  rows each shape reads from ``chunks`` (both read 10, so the extra time is in the graph search,
  not in reading rows). Times are the server's own ``r_total_time_ms``, median over the questions,
  after one untimed warm-up pass; recall@10 is against the exact top 10.
- ``conversion``: ``SELECT BENCHMARK(1000, VEC_FromText(?))`` gives the cost of one conversion of a
  question vector written as text by ``quantrag.embedding.to_vector_text`` (the same text as
  ``make traps``). Then the exact scan (``IGNORE INDEX``) over the first N rows, N from 500 to all,
  with the vector as text inside ``VEC_FromText`` and as bytes converted once. If the conversion is
  repeated per row, the difference grows in proportion to N, by about one conversion per row.
  ``TIMED_QUESTIONS`` questions, median.

Writes ``results/mechanisms.csv`` (columns run, part, setting, shape, median_ms, recall,
rows_read, per_row_us), or ``results/mechanisms_<run>.csv`` with a run name, and prints each row.
``RUNS`` runs.

Usage: .venv/bin/python -m quantrag.mechanisms [run_name]   (or: make mechanisms)
"""

import csv
import json
import os
import statistics
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

from pymysql.cursors import Cursor

from quantrag.builds import SET_EF_SQL, Question, load_questions
from quantrag.db import connect
from quantrag.embedding import embed, load_model, to_vector_text
from quantrag.evaluate import INDEXED_SQL, K
from quantrag.metrics import overlap_recall
from quantrag.queries import FILTERED_INDEX_SQL, filtered_params
from quantrag.runs import results_path
from quantrag.search import QUERY_PREFIX

RUNS = 2
EF_VALUES = [20, 200, 1000, 2000, 4000, 5103, 10000]
ROW_LIMITS = [500, 1000, 2000, 3000, 4000, 6000]      # 6000: every row (ids end at 5,103)
TIMED_QUESTIONS = 10
BENCHMARK_LOOPS = 1000

QUESTION_TEXTS_SQL = "SELECT question_text FROM questions ORDER BY question_id LIMIT %s"
BENCHMARK_SQL = "SELECT BENCHMARK(%s, VEC_FromText(%s))"
TO_BINARY_SQL = "SELECT VEC_FromText(%s)"
ROWS_UPTO_SQL = "SELECT COUNT(*) FROM chunks WHERE chunk_id <= %s"
SCAN_TEXT_SQL = ("SELECT chunk_id FROM chunks IGNORE INDEX (embedding) WHERE chunk_id <= %s "
                 "ORDER BY VEC_DISTANCE_COSINE(embedding, VEC_FromText(%s)) LIMIT %s")
SCAN_BYTES_SQL = ("SELECT chunk_id FROM chunks IGNORE INDEX (embedding) WHERE chunk_id <= %s "
                  "ORDER BY VEC_DISTANCE_COSINE(embedding, %s) LIMIT %s")


def analyzed(cursor: Cursor, sql: str, params: Tuple[Any, ...]) -> Tuple[float, int]:
    """The statement's total time as the server measured it, and the rows read from ``chunks``."""
    cursor.execute("ANALYZE FORMAT=JSON " + sql, params)
    row = cursor.fetchone()
    assert row is not None
    plan: Dict[str, Any] = json.loads(row[0])
    block = plan["query_block"]
    tables = [step["table"] for step in block.get("nested_loop", []) if "table" in step]
    chunks = [t for t in tables if t.get("table_name") in ("chunks", "c")]
    return float(block["r_total_time_ms"]), int(chunks[0]["r_rows"]) if chunks else -1


def join_width(cursor: Cursor, run: int, questions: List[Question]) -> List[Dict[str, Any]]:
    shapes = {"chunks only": lambda v: (INDEXED_SQL, (v, K), 0),
              "join articles": lambda v: (FILTERED_INDEX_SQL, filtered_params(v, None, None, K), 4)}
    rows: List[Dict[str, Any]] = []
    for ef in EF_VALUES:
        cursor.execute(SET_EF_SQL, (ef,))
        for shape, statement in shapes.items():
            for vector, _correct, _truth in questions:            # warm-up pass, not recorded
                sql, params, _ = statement(vector)
                cursor.execute(sql, params)
                cursor.fetchall()
            times: List[float] = []
            recall: List[float] = []
            read: List[int] = []
            for vector, _correct, truth in questions:
                sql, params, id_column = statement(vector)
                ms, rows_read = analyzed(cursor, sql, params)
                times.append(ms)
                read.append(rows_read)
                cursor.execute(sql, params)
                recall.append(overlap_recall([r[id_column] for r in cursor.fetchall()], truth))
            rows.append({"run": run, "part": "join_width", "setting": ef, "shape": shape,
                         "median_ms": round(statistics.median(times), 3),
                         "recall": round(statistics.mean(recall), 4),
                         "rows_read": max(read), "per_row_us": ""})
    return rows


def timed(cursor: Cursor, sql: str, params: Tuple[Any, ...]) -> float:
    start = time.perf_counter()
    cursor.execute(sql, params)
    cursor.fetchall()
    return (time.perf_counter() - start) * 1000


def conversion(cursor: Cursor, run: int, texts: List[str]) -> List[Dict[str, Any]]:
    vectors: List[bytes] = []
    for text in texts:
        cursor.execute(TO_BINARY_SQL, (text,))
        row = cursor.fetchone()
        assert row is not None
        vectors.append(row[0])                                    # converted once, for the bytes form
    rows: List[Dict[str, Any]] = []
    bench = [timed(cursor, BENCHMARK_SQL, (BENCHMARK_LOOPS, t)) for t in texts]
    one_ms = statistics.median(bench)
    rows.append({"run": run, "part": "conversion", "setting": BENCHMARK_LOOPS,
                 "shape": "BENCHMARK VEC_FromText", "median_ms": round(one_ms, 3), "recall": "",
                 "rows_read": "", "per_row_us": round(one_ms / BENCHMARK_LOOPS * 1000, 2)})
    for limit in ROW_LIMITS:
        cursor.execute(ROWS_UPTO_SQL, (limit,))
        count_row = cursor.fetchone()
        assert count_row is not None
        scanned = int(count_row[0])
        for text, vector in zip(texts, vectors):                  # warm-up pass, not recorded
            timed(cursor, SCAN_TEXT_SQL, (limit, text, K))
            timed(cursor, SCAN_BYTES_SQL, (limit, vector, K))
        as_text = statistics.median(timed(cursor, SCAN_TEXT_SQL, (limit, t, K)) for t in texts)
        as_bytes = statistics.median(timed(cursor, SCAN_BYTES_SQL, (limit, v, K)) for v in vectors)
        for shape, ms, per_row in (("text in VEC_FromText", as_text,
                                    round((as_text - as_bytes) / scanned * 1000, 2)),
                                   ("bytes converted once", as_bytes, "")):
            rows.append({"run": run, "part": "conversion", "setting": scanned, "shape": shape,
                         "median_ms": round(ms, 3), "recall": "", "rows_read": scanned,
                         "per_row_us": per_row})
    return rows


def main() -> None:
    run_name: Optional[str] = sys.argv[1] if len(sys.argv) > 1 else None
    out_path = results_path("mechanisms", run_name)
    conn = connect()
    cursor = conn.cursor()
    cursor.execute(QUESTION_TEXTS_SQL, (TIMED_QUESTIONS,))
    model = load_model()
    texts = [to_vector_text(v) for v in embed(model, [QUERY_PREFIX + r[0] for r in cursor.fetchall()])]
    questions = load_questions(model)

    results: List[Dict[str, Any]] = []
    for run in range(1, RUNS + 1):
        for row in join_width(cursor, run, questions) + conversion(cursor, run, texts):
            results.append(row)
            print(row, flush=True)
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
