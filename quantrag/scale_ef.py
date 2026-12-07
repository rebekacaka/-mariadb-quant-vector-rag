"""Why the unfiltered search loses recall at 102,060 rows: the search width, or near-ties?

``make scale`` (``quantrag.scale``) found that the plain 10-nearest search through the index kept
recall@10 at 0.87 to 0.94 up to 25,515 rows, then fell to 0.16 to 0.29 at 102,060, with the
default 16 MiB and with a 1 GiB ``mhnsw_max_cache_size``. Its filtered searches, which read the
index further until enough rows pass, held up far better with the large cache. Two explanations
fit, and this experiment separates them:

- **The search is too narrow.** The index keeps ``mhnsw_ef_search`` candidates (20 by default).
  Then recall@10 should rise as ``mhnsw_ef_search`` is raised.
- **Near-ties.** Each passage has 19 synthetic copies at almost the same distance from a
  question, so the index may return rows just as near as the true 10, only not the same ids.
  Then the *distance* recall should stay high where the id recall is low: the share of returned
  rows that are no farther than the exact scan's 10th row (plus a small tolerance).

It rebuilds the scratch table of ``quantrag.scale`` (the same rows, the same seed) at 5,103,
25,515 and 102,060 rows with the 1 GiB cache, so the whole graph stays cached, and asks the 60
questions for their 10 nearest by exact scan and through the index at ``mhnsw_ef_search`` 20 (the
default) up to 640. Recall@10 by id, the distance recall and the median time per question are
written for each. ``RUNS`` runs, each with fresh builds. Sets ``mhnsw_max_cache_size`` as root and
restores the default at the end; ``mhnsw_ef_search`` is set for this session only. The real tables
are never modified.

Writes ``results/scale_ef.csv`` (columns run, copies, rows, ef_search, recall, distance_recall,
median_ms), or ``results/scale_ef_<run>.csv``.

Usage: .venv/bin/python -m quantrag.scale_ef [run_name]   (or: make scale-ef)
"""

import csv
import os
import statistics
import sys
import time
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
from pymysql.cursors import Cursor

from quantrag.db import connect
from quantrag.embedding import embed, load_model, to_vector_text
from quantrag.metrics import overlap_recall
from quantrag.scale import (DIMENSIONS, GET_CACHE_SQL, QUESTIONS_SQL, SEED, SET_CACHE_DEFAULT_SQL,
                            SET_CACHE_SQL, SOURCE_SQL, VECTOR_SQL, DROP_SQL, fill, grow, scalar)
from quantrag.runs import results_path
from quantrag.search import QUERY_PREFIX

RUNS = 2
COPIES = [1, 5, 20]
EF_SEARCH = [20, 40, 80, 160, 320, 640]
CACHE_BYTES = 1024 ** 3
K = 10
# cosine distances are FLOAT arithmetic; a returned row this much farther still counts as a tie
TIE_TOLERANCE = 1e-6

SET_EF_SQL = "SET SESSION mhnsw_ef_search = %s"
INDEX_SQL = ("SELECT chunk_id, VEC_DISTANCE_COSINE(embedding, %s) AS distance FROM chunks_scale "
             "ORDER BY distance LIMIT %s")
EXACT_SQL = ("SELECT chunk_id, VEC_DISTANCE_COSINE(embedding, %s) AS distance "
             "FROM chunks_scale IGNORE INDEX (embedding) ORDER BY distance LIMIT %s")


def distance_recall(found: Sequence[float], exact: Sequence[float], k: int) -> float:
    """Share of the ``k`` wanted rows that the search returned no farther than the exact k-th.

    ``found`` are the distances the search returned, ``exact`` those of the exact scan, both
    sorted. A returned row as near as the true k-th neighbour is as good an answer even when it is
    a different row with the same distance; a missing row counts as a miss.
    """
    if not exact:
        return 1.0
    limit = exact[min(k, len(exact)) - 1] + TIE_TOLERANCE
    return sum(1 for d in found[:k] if d <= limit) / min(k, len(exact))


def search_pass(cursor: Cursor, sql: str, vectors: Sequence[bytes]
                ) -> Tuple[List[List[int]], List[List[float]], float]:
    """One untimed warm-up pass, then a timed one: (ids, distances, median ms)."""
    for v in vectors:
        cursor.execute(sql, (v, K))
        cursor.fetchall()
    ids: List[List[int]] = []
    dists: List[List[float]] = []
    times: List[float] = []
    for v in vectors:
        start = time.perf_counter()
        cursor.execute(sql, (v, K))
        rows = cursor.fetchall()
        times.append((time.perf_counter() - start) * 1000)
        ids.append([int(r[0]) for r in rows])
        dists.append([float(r[1]) for r in rows])
    return ids, dists, statistics.median(times)


def main() -> None:
    out_path = results_path("scale_ef", sys.argv[1] if len(sys.argv) > 1 else None)
    model = load_model()
    conn = connect()
    admin = connect(admin=True)
    cursor = conn.cursor()
    admin_cursor = admin.cursor()
    results: List[Dict[str, Any]] = []
    try:
        cursor.execute(SOURCE_SQL)
        source = cursor.fetchall()
        articles = [int(r[0]) for r in source]
        words = [int(r[1]) for r in source]
        vectors = np.vstack([np.frombuffer(bytes(r[2]), dtype="<f4") for r in source])
        assert vectors.shape[1] == DIMENSIONS
        cursor.execute(QUESTIONS_SQL)
        texts = [QUERY_PREFIX + str(r[0]) for r in cursor.fetchall()]
        question_vectors: List[bytes] = []
        for v in embed(model, texts):
            question_vectors.append(bytes(scalar(cursor, VECTOR_SQL, (to_vector_text(v),))))

        admin_cursor.execute(SET_CACHE_SQL, (CACHE_BYTES,))
        assert int(scalar(admin_cursor, GET_CACHE_SQL)) == CACHE_BYTES
        for run in range(1, RUNS + 1):
            for copies in COPIES:
                rng = np.random.default_rng(SEED + copies)    # the rows of quantrag.scale
                grown = grow(vectors, copies, rng)
                fill(cursor, conn, articles, words, grown)
                truth, truth_dists, _ = search_pass(cursor, EXACT_SQL, question_vectors)
                for ef in EF_SEARCH:
                    cursor.execute(SET_EF_SQL, (ef,))
                    ids, dists, ms = search_pass(cursor, INDEX_SQL, question_vectors)
                    out = {"run": run, "copies": copies, "rows": len(grown), "ef_search": ef,
                           "recall": round(statistics.mean(
                               overlap_recall(f, t) for f, t in zip(ids, truth)), 4),
                           "distance_recall": round(statistics.mean(
                               distance_recall(f, t, K) for f, t in zip(dists, truth_dists)), 4),
                           "median_ms": round(ms, 3)}
                    results.append(out)
                    print(out, flush=True)
                cursor.execute(SET_EF_SQL, (EF_SEARCH[0],))
    finally:
        admin_cursor.execute(SET_CACHE_DEFAULT_SQL)  # never leave the server with our setting
        cursor.execute(DROP_SQL)                    # never leave the scratch table behind
        cursor.close()
        admin_cursor.close()
        conn.close()
        admin.close()

    os.makedirs("results", exist_ok=True)
    with open(out_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)
    print("wrote", out_path)


if __name__ == "__main__":
    main()
