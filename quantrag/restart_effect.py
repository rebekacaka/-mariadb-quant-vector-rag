"""Experiment E-7: is the lower recall right after a server restart a cache effect?

MariaDB keeps the HNSW graph of a vector index in an in-memory cache of at most
``mhnsw_max_cache_size`` bytes (16 MiB by default; our index is 13.6 MB on disk). Earlier we saw
recall@10 at ``mhnsw_ef_search`` 10 drop from 0.870 to 0.828 in the first pass after a restart
(``results/sweep_c_restart.csv``: run 1 against runs 2 to 5). If
the cache causes it, how the cache was filled should change recall, which a search engine should
not do. Three conditions, each starting from a fresh ``docker compose restart db``:

- ``plain``: 4 consecutive passes at ef 10;
- ``wide_warmup``: one pass at ef 160 first (it visits much more of the graph), then 4 passes at
  ef 10;
- ``small_cache``: ``SET GLOBAL mhnsw_max_cache_size`` to its minimum (1 MiB), then 4 passes at
  ef 10; the variable is set back to ``DEFAULT`` afterwards, also on error.

A pass is the 60 questions; its recall@10 is measured against the exact top 10 (``IGNORE INDEX``,
which does not use the cache), computed once before the first restart. ``RUNS`` runs. The
prediction was written down before the first run; the README section "Every index build is a
different graph" states it with the result.

The script restarts the database container, so it needs Docker and must not run while something
else uses the database. The data is not changed.

Writes ``results/restart_effect.csv`` (columns run, condition, pass, ef_search, recall, median_ms),
or ``results/restart_effect_<run>.csv`` with a run name.

Usage: .venv/bin/python -m quantrag.restart_effect [run_name]   (or: make restart-effect)
"""

import csv
import os
import statistics
import subprocess
import sys
import time
from typing import Any, Dict, List, Tuple

from pymysql.connections import Connection
from pymysql.cursors import Cursor

from quantrag.db import connect
from quantrag.embedding import embed, load_model, to_vector_text
from quantrag.evaluate import EXACT_SQL, INDEXED_SQL, K
from quantrag.metrics import overlap_recall
from quantrag.runs import results_path
from quantrag.search import QUERY_PREFIX

RUNS = 2
PASSES = 4
EF = 10
WIDE_EF = 160
CONDITIONS = ["plain", "wide_warmup", "small_cache"]

SET_EF_SQL = "SET SESSION mhnsw_ef_search = %s"
SET_CACHE_MIN_SQL = "SET GLOBAL mhnsw_max_cache_size = 1048576"
SET_CACHE_DEFAULT_SQL = "SET GLOBAL mhnsw_max_cache_size = DEFAULT"
RESTART_CMD = ["docker", "compose", "restart", "db"]
WAIT_CMD = ["docker", "compose", "up", "-d", "--wait"]


def restart() -> Connection:
    """Restart the database container and return a new connection once it is healthy."""
    subprocess.run(RESTART_CMD, check=True, capture_output=True)
    subprocess.run(WAIT_CMD, check=True, capture_output=True)
    for _ in range(30):                       # healthy can precede accepting our user by a moment
        try:
            return connect()
        except Exception:                     # noqa: BLE001  (any connection error: retry)
            time.sleep(1)
    return connect()


def set_global(sql: str) -> None:
    """Run a fixed ``SET GLOBAL`` statement as root: the application user holds no server-wide
    privilege (quantrag.db). The variable is global-only, so the connection that sets it does not
    have to be the one that searches."""
    conn = connect(admin=True)
    with conn.cursor() as cursor:
        cursor.execute(sql)
    conn.close()


def one_pass(cursor: Cursor, ef: int, vectors: List[bytes], truth: List[List[int]]) -> Tuple[float, float]:
    cursor.execute(SET_EF_SQL, (ef,))
    recalls: List[float] = []
    times: List[float] = []
    for vector, true_ids in zip(vectors, truth):
        start = time.perf_counter()
        cursor.execute(INDEXED_SQL, (vector, K))
        ids = [row[0] for row in cursor.fetchall()]
        times.append((time.perf_counter() - start) * 1000)
        recalls.append(overlap_recall(ids, true_ids))
    return statistics.mean(recalls), statistics.median(times)


def main() -> None:
    out_path = results_path("restart_effect", sys.argv[1] if len(sys.argv) > 1 else None)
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
        vectors.append(row[0])
        cursor.execute(EXACT_SQL, (row[0], K))
        truth.append([r[0] for r in cursor.fetchall()])
    conn.close()

    results: List[Dict[str, Any]] = []
    try:
        for run in range(1, RUNS + 1):
            for condition in CONDITIONS:
                conn = restart()
                cursor = conn.cursor()
                if condition == "small_cache":
                    set_global(SET_CACHE_MIN_SQL)
                if condition == "wide_warmup":
                    recall, ms = one_pass(cursor, WIDE_EF, vectors, truth)
                    results.append({"run": run, "condition": condition, "pass": 0,
                                    "ef_search": WIDE_EF, "recall": round(recall, 4),
                                    "median_ms": round(ms, 3)})
                    print(results[-1])
                for number in range(1, PASSES + 1):
                    recall, ms = one_pass(cursor, EF, vectors, truth)
                    results.append({"run": run, "condition": condition, "pass": number,
                                    "ef_search": EF, "recall": round(recall, 4),
                                    "median_ms": round(ms, 3)})
                    print(results[-1])
                set_global(SET_CACHE_DEFAULT_SQL)
                conn.close()
    finally:
        set_global(SET_CACHE_DEFAULT_SQL)     # never leave the small cache behind

    os.makedirs("results", exist_ok=True)
    with open(out_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)
    print("wrote", out_path)


if __name__ == "__main__":
    main()
