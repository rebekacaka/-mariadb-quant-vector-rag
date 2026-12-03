"""Experiment E-12: what the vector index costs inside MariaDB (where it is the worse home).

Keeping vectors in the database has a price, and this script measures three parts of it on our
5,103 passages, so the README can weigh it against the gains rather than argue:

1. **Write cost.** Two scratch copies of ``chunks`` are made with ``CREATE TABLE ... LIKE chunks``;
   the vector index is dropped from one of them while it is still empty. The same rows are then
   inserted into both with ``INSERT ... SELECT * FROM chunks``, and the time is compared. Both
   copies keep the FULLTEXT and ``word_count`` indexes, so the difference is the vector index.
   Then the index is added to the filled copy with ``ALTER TABLE ... ADD VECTOR INDEX``: building it
   once after loading, as a bulk load would.
2. **Storage.** InnoDB keeps the HNSW graph in its own hidden tablespace (``<table>#i#<n>``), which
   ``information_schema.TABLES.INDEX_LENGTH`` does not count. Sizes are read from
   ``information_schema.INNODB_SYS_TABLESPACES`` and set against the raw vectors
   (5,103 x 384 x 4 bytes).
3. **Where the time of a search goes.** The embedding model runs outside the database, in Python.
   For the 60 questions, the median time to embed one question is compared with the median time of
   the vector search itself (``VECTOR_SQL``, k = 5).

``RUNS`` runs; the scratch tables are dropped at the end (also on error). The real ``chunks`` table
is only read.

Writes ``results/native_cost.csv`` (columns run, measure, value, unit), or
``results/native_cost_<run>.csv`` with a run name, and prints each row.

Usage: .venv/bin/python -m quantrag.native_cost [run_name]   (or: make native-cost)
"""

import csv
import os
import statistics
import sys
import time
from typing import Any, Dict, List

from pymysql.cursors import Cursor

from quantrag.db import connect
from quantrag.embedding import embed, load_model, to_vector_text
from quantrag.queries import VECTOR_SQL, vector_params
from quantrag.runs import results_path
from quantrag.search import QUERY_PREFIX

RUNS = 2
DIMENSIONS = 384
FLOAT_BYTES = 4

DROP_SQL = ["DROP TABLE IF EXISTS cost_noidx", "DROP TABLE IF EXISTS cost_idx"]
CREATE_SQL = ["CREATE TABLE cost_noidx LIKE chunks",
              "ALTER TABLE cost_noidx DROP INDEX embedding",
              "CREATE TABLE cost_idx LIKE chunks"]
FILL_NOIDX_SQL = "INSERT INTO cost_noidx SELECT * FROM chunks"
FILL_IDX_SQL = "INSERT INTO cost_idx SELECT * FROM chunks"
ADD_INDEX_SQL = "ALTER TABLE cost_noidx ADD VECTOR INDEX (embedding) M=6 DISTANCE=COSINE"
COUNT_SQL = "SELECT COUNT(*) FROM chunks"
# file sizes of a table's own tablespace and of its hidden vector index tablespace(s)
TABLESPACE_SQL = """
SELECT COALESCE(SUM(CASE WHEN NAME = CONCAT(DATABASE(), '/', %s) THEN FILE_SIZE END), 0),
       COALESCE(SUM(CASE WHEN NAME LIKE CONCAT(DATABASE(), '/', %s, '#i#%%') THEN FILE_SIZE END), 0)
FROM information_schema.INNODB_SYS_TABLESPACES
"""
INDEX_LENGTH_SQL = ("SELECT INDEX_LENGTH FROM information_schema.TABLES "
                    "WHERE TABLE_SCHEMA = DATABASE() AND TABLE_NAME = %s")


def timed_ms(cursor: Cursor, sql: str) -> float:
    start = time.perf_counter()
    cursor.execute(sql)
    return (time.perf_counter() - start) * 1000


def one_value(cursor: Cursor, sql: str, params: Any = None) -> Any:
    cursor.execute(sql, params)
    row = cursor.fetchone()
    assert row is not None
    return row


def write_cost(cursor: Cursor, admin_cursor: Cursor, run: int) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    try:
        for sql in DROP_SQL + CREATE_SQL:
            cursor.execute(sql)
        no_index_ms = timed_ms(cursor, FILL_NOIDX_SQL)
        with_index_ms = timed_ms(cursor, FILL_IDX_SQL)
        cursor.connection.commit()
        # INNODB_SYS_TABLESPACES is server-wide (PROCESS privilege): read as root, see quantrag.db
        table_bytes, vector_index_bytes = one_value(admin_cursor, TABLESPACE_SQL, ("cost_idx", "cost_idx"))
        (index_length,) = one_value(cursor, INDEX_LENGTH_SQL, ("cost_idx",))
        add_index_ms = timed_ms(cursor, ADD_INDEX_SQL)
        rows += [
            {"run": run, "measure": "insert_without_vector_index", "value": round(no_index_ms, 1), "unit": "ms"},
            {"run": run, "measure": "insert_with_vector_index", "value": round(with_index_ms, 1), "unit": "ms"},
            {"run": run, "measure": "add_vector_index_after_load", "value": round(add_index_ms, 1), "unit": "ms"},
            {"run": run, "measure": "table_tablespace", "value": int(table_bytes), "unit": "bytes"},
            {"run": run, "measure": "vector_index_tablespace", "value": int(vector_index_bytes), "unit": "bytes"},
            {"run": run, "measure": "information_schema_index_length", "value": int(index_length), "unit": "bytes"},
        ]
    finally:
        for sql in DROP_SQL:                 # never leave the scratch tables behind
            cursor.execute(sql)
    return rows


def search_time(cursor: Cursor, run: int, texts: List[str]) -> List[Dict[str, Any]]:
    model = load_model()
    embed(model, texts[:1])                  # warm-up: the first call loads weights lazily
    embed_ms: List[float] = []
    search_ms: List[float] = []
    for text in texts:
        start = time.perf_counter()
        values = embed(model, [text])[0]
        embed_ms.append((time.perf_counter() - start) * 1000)
        vector = one_value(cursor, "SELECT VEC_FromText(%s)", (to_vector_text(values),))[0]
        cursor.execute(VECTOR_SQL, vector_params(vector, 5))   # warm-up for this question
        cursor.fetchall()
        start = time.perf_counter()
        cursor.execute(VECTOR_SQL, vector_params(vector, 5))
        cursor.fetchall()
        search_ms.append((time.perf_counter() - start) * 1000)
    return [
        {"run": run, "measure": "embed_one_question_median", "value": round(statistics.median(embed_ms), 2), "unit": "ms"},
        {"run": run, "measure": "vector_search_median", "value": round(statistics.median(search_ms), 3), "unit": "ms"},
    ]


def main() -> None:
    out_path = results_path("native_cost", sys.argv[1] if len(sys.argv) > 1 else None)
    conn = connect()
    cursor = conn.cursor()
    admin_conn = connect(admin=True)
    admin_cursor = admin_conn.cursor()
    cursor.execute("SELECT question_text FROM questions ORDER BY question_id")
    texts = [QUERY_PREFIX + row[0] for row in cursor.fetchall()]
    (chunk_count,) = one_value(cursor, COUNT_SQL)

    results: List[Dict[str, Any]] = []
    for run in range(1, RUNS + 1):
        rows = write_cost(cursor, admin_cursor, run)
        rows.append({"run": run, "measure": "raw_vectors", "unit": "bytes",
                     "value": int(chunk_count) * DIMENSIONS * FLOAT_BYTES})
        rows += search_time(cursor, run, texts)
        for row in rows:
            print(row)
        results += rows
    admin_conn.close()
    cursor.close()
    conn.close()

    os.makedirs("results", exist_ok=True)
    with open(out_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["run", "measure", "value", "unit"])
        writer.writeheader()
        writer.writerows(results)
    print("wrote", out_path)


if __name__ == "__main__":
    main()
