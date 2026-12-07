"""Experiment: does a filtered vector search keep its recall without a join?

Every statement of ``quantrag.filters`` joins ``articles``, and ``quantrag.join_path`` showed that a
join makes MariaDB search the whole HNSW graph. So the recall of 1.000 measured there might come
from the join and not from filtering. Here the filter is on ``chunks`` itself (``word_count``) and
the same filter is run with and without the join, at several ``mhnsw_ef_search`` values, against
the exact scan (``IGNORE INDEX``) over the 60 questions. ``EXPLAIN``'s key for ``chunks`` is
recorded, because a selective filter can make the optimizer pick the ``word_count`` index instead.

Reads ``chunks`` and ``questions``; writes ``results/filter_single.csv`` (columns run, min_words,
selectivity, ef_search, shape, key, recall, short, median_ms), or ``results/filter_single_<run>.csv``.

Usage: .venv/bin/python -m quantrag.filter_single [run_name]   (or: make filter-single)
"""

import csv
import os
import statistics
import sys
import time
from typing import Any, Dict, List, Tuple

from quantrag.db import connect_or_exit
from quantrag.embedding import embed, load_model, to_vector_text
from quantrag.metrics import overlap_recall
from quantrag.queries import FILTERED_INDEX_SQL, filtered_params
from quantrag.runs import results_path
from quantrag.search import QUERY_PREFIX

RUNS = 2
K = 5
MIN_WORDS = [50, 100, 150, 200]
EF_VALUES = [10, 20, 40, 100]

SINGLE_SQL = ("SELECT chunk_id FROM chunks WHERE word_count >= %s "
              "ORDER BY VEC_DISTANCE_COSINE(embedding, %s) LIMIT %s")
EXACT_SQL = ("SELECT chunk_id FROM chunks IGNORE INDEX (embedding) WHERE word_count >= %s "
             "ORDER BY VEC_DISTANCE_COSINE(embedding, %s) LIMIT %s")
SHARE_SQL = "SELECT AVG(word_count >= %s) FROM chunks"
SET_EF_SQL = "SET SESSION mhnsw_ef_search = %s"


def statement(shape: str, vector: bytes, min_words: int) -> Tuple[str, Tuple[Any, ...], int]:
    """SQL, parameters and the column that holds chunk_id."""
    if shape == "single table":
        return SINGLE_SQL, (min_words, vector, K), 0
    return FILTERED_INDEX_SQL, filtered_params(vector, None, min_words, K), 4


def main() -> None:
    out_path = results_path("filter_single", sys.argv[1] if len(sys.argv) > 1 else None)
    model = load_model()
    conn = connect_or_exit()
    results: List[Dict[str, Any]] = []
    with conn.cursor() as cursor:
        cursor.execute("SELECT question_text FROM questions ORDER BY question_id")
        texts = [QUERY_PREFIX + row[0] for row in cursor.fetchall()]
        vectors: List[bytes] = []
        for values in embed(model, texts):
            cursor.execute("SELECT VEC_FromText(%s)", (to_vector_text(values),))
            row = cursor.fetchone()
            assert row is not None
            vectors.append(row[0])
        for run in range(1, RUNS + 1):
            for min_words in MIN_WORDS:
                cursor.execute(SHARE_SQL, (min_words,))
                share = cursor.fetchone()
                assert share is not None
                truth: List[List[int]] = []
                for v in vectors:
                    cursor.execute(EXACT_SQL, (min_words, v, K))
                    truth.append([r[0] for r in cursor.fetchall()])
                for ef in EF_VALUES:
                    cursor.execute(SET_EF_SQL, (ef,))
                    for shape in ("single table", "join articles"):
                        sql, params, column = statement(shape, vectors[0], min_words)
                        cursor.execute("EXPLAIN " + sql, params)
                        names = [d[0] for d in cursor.description or []]
                        plan = [dict(zip(names, r)) for r in cursor.fetchall()]
                        key = next(p["key"] for p in plan if p["table"] in ("chunks", "c"))
                        found: List[List[int]] = []
                        times: List[float] = []
                        for v in vectors:
                            sql, params, column = statement(shape, v, min_words)
                            start = time.perf_counter()
                            cursor.execute(sql, params)
                            rows = cursor.fetchall()
                            times.append((time.perf_counter() - start) * 1000)
                            found.append([r[column] for r in rows])
                        out = {"run": run, "min_words": min_words,
                               "selectivity": round(float(share[0]), 3), "ef_search": ef,
                               "shape": shape, "key": key,
                               "recall": round(statistics.mean(
                                   overlap_recall(f, t) for f, t in zip(found, truth)), 4),
                               "short": sum(len(f) < K for f in found),
                               "median_ms": round(statistics.median(times), 3)}
                        results.append(out)
                        print(out)
        cursor.execute("SET SESSION mhnsw_ef_search = DEFAULT")
    conn.close()
    os.makedirs("results", exist_ok=True)
    with open(out_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)
    print("wrote", out_path)


if __name__ == "__main__":
    main()
