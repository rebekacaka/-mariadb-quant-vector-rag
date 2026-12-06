"""Experiment: why a fresh load can make the tutorial's joins skip the vector index.

The fresh-clone check of 2026-12-06 (checks/fresh-clone-2026-12-06.md) got a different plan for
two tutorial statements than our build. The join ordered by distance (tutorial step 4) and the
`risk` filter (step 5) read ``articles`` first and computed the distance of every passage of each
article, an exact search; our build walks the vector index in distance order. The rows were the
same. In the fresh-clone plan the optimizer estimated one passage per article (``c ref ... rows
1``); the real figure is 25.

The optimizer's estimates come from InnoDB's statistics. InnoDB recomputes them in a background
thread after a table has changed by about 10%, at most once every 10 seconds per table, or at once
on ``ANALYZE TABLE``. Ingest loads 204 articles with one commit each in a few seconds, so a query
right after it can see statistics taken while ``chunks`` held only a few rows. Reading the
statistics (``SHOW INDEX``, ``information_schema.STATISTICS``) can itself refresh what the
optimizer uses, so this experiment never reads them before a plan it records.

Each build: scratch tables ``articles_build`` and ``chunks_build`` created ``LIKE`` the real tables
(vector index included) with the schema's foreign key, filled with one commit per article in
article order, as ``quantrag.ingest`` does. Then the plans are recorded twice: ``before``, straight
after the last commit, and ``after`` one action:

- ``wait``: ``WAIT_SECONDS`` of nothing, the time the background thread has to catch up;
- ``read_statistics``: one ``SELECT`` on ``information_schema.STATISTICS`` for ``chunks_build``;
- ``analyze``: ``ANALYZE TABLE articles_build, chunks_build``.

For both statements: the table the plan reads first and its key, whether it uses the vector index,
and the share of the exact top 5 (``IGNORE INDEX``) it returned (rows compared whole: the tutorial
statements return no passage id). Then, after the plans, the optimizer's row estimate for
``chunks_build`` (``EXPLAIN`` of a full scan; the table holds 5,103 rows). The query vector is the
tutorial's ``@q``, the stored embedding of the introduction of "Implied volatility", so no model is
needed. ``BUILDS`` builds per action and run, ``RUNS`` runs. The real tables are never modified.

Writes ``results/plan_stats.csv`` (columns run, build, action, phase, statement, first_table,
first_key, vector_index, recall, estimated_rows), or ``results/plan_stats_<run>.csv`` with a run
name.

Usage: .venv-sql/bin/python -m quantrag.plan_stats [run_name]   (or: make plan-stats)
"""

import csv
import os
import sys
import time
from typing import Any, Callable, Dict, List, Sequence, Tuple

from pymysql.cursors import Cursor

from quantrag.db import connect
from quantrag.queries import plan_rows, uses_vector_index
from quantrag.runs import results_path

BUILDS = 3
RUNS = 2
WAIT_SECONDS = 30
K = 5
CATEGORY = "risk"

DROP_SQL = ["DROP TABLE IF EXISTS chunks_build", "DROP TABLE IF EXISTS articles_build"]
CREATE_SQL = ["CREATE TABLE articles_build LIKE articles",
              "CREATE TABLE chunks_build LIKE chunks",
              "ALTER TABLE chunks_build ADD CONSTRAINT chunks_build_article FOREIGN KEY "
              "(article_id) REFERENCES articles_build (article_id)"]
ARTICLE_IDS_SQL = "SELECT article_id FROM articles ORDER BY article_id"
FILL_ARTICLE_SQL = "INSERT INTO articles_build SELECT * FROM articles WHERE article_id = %s"
FILL_CHUNKS_SQL = "INSERT INTO chunks_build SELECT * FROM chunks WHERE article_id = %s"
ANALYZE_SQL = "ANALYZE TABLE articles_build, chunks_build"
READ_STATISTICS_SQL = ("SELECT INDEX_NAME, CARDINALITY FROM information_schema.STATISTICS "
                       "WHERE TABLE_SCHEMA = DATABASE() AND TABLE_NAME = 'chunks_build'")
ROWS_ESTIMATE_SQL = "EXPLAIN SELECT * FROM chunks_build"
QUERY_VECTOR_SQL = """
SELECT c.embedding FROM chunks c JOIN articles a ON a.article_id = c.article_id
WHERE a.title = %s AND c.chunk_index = 0
"""
QUERY_TITLE = "Implied volatility"

# The two tutorial statements (TUTORIAL.md steps 4 and 5, sql/examples.sql) with the table names
# changed, each with its exact version: the select list matters, because ``a.title`` alone can be
# read from the ``title`` index of ``articles`` (a covering index scan), which makes reading the
# articles first cheap in the optimizer's eyes.
JOIN_SQL = """
SELECT a.title, VEC_DISTANCE_COSINE(c.embedding, %s) AS distance
FROM chunks_build c JOIN articles_build a ON a.article_id = c.article_id
ORDER BY distance LIMIT %s
"""
JOIN_EXACT_SQL = """
SELECT a.title, VEC_DISTANCE_COSINE(c.embedding, %s) AS distance
FROM chunks_build c IGNORE INDEX (embedding) JOIN articles_build a ON a.article_id = c.article_id
ORDER BY distance LIMIT %s
"""
FILTER_SQL = """
SELECT a.title, c.section, ROUND(VEC_DISTANCE_COSINE(c.embedding, %s), 3) AS dist
FROM chunks_build c JOIN articles_build a ON a.article_id = c.article_id
WHERE a.category = %s
ORDER BY VEC_DISTANCE_COSINE(c.embedding, %s) LIMIT %s
"""
FILTER_EXACT_SQL = """
SELECT a.title, c.section, ROUND(VEC_DISTANCE_COSINE(c.embedding, %s), 3) AS dist
FROM chunks_build c IGNORE INDEX (embedding) JOIN articles_build a ON a.article_id = c.article_id
WHERE a.category = %s
ORDER BY VEC_DISTANCE_COSINE(c.embedding, %s) LIMIT %s
"""
STATEMENTS: Dict[str, Tuple[str, str]] = {
    "join": (JOIN_SQL, JOIN_EXACT_SQL),
    "filter_risk": (FILTER_SQL, FILTER_EXACT_SQL),
}


def statement_params(statement: str, vector: bytes) -> Tuple[Any, ...]:
    """Bound parameters for a statement of ``STATEMENTS``, in the order of its ``%s``."""
    if statement == "join":
        return (vector, K)
    if statement == "filter_risk":
        return (vector, CATEGORY, vector, K)
    raise KeyError(statement)


def row_recall(found: Sequence[Tuple[Any, ...]], truth: Sequence[Tuple[Any, ...]]) -> float:
    """Share of the exact result's rows that the statement also returned; 1.0 for an empty truth.

    The tutorial statements return no passage id, so rows are compared whole (title, distance,
    and section where selected); both plans compute the distance from the same stored vectors.
    """
    if not truth:
        return 1.0
    return len(set(found) & set(truth)) / len(set(truth))


def first_read(plan: Sequence[Dict[str, Any]]) -> Tuple[str, str]:
    """(table, key) of the first row of an ``EXPLAIN``: the table the join starts from."""
    if not plan:
        raise ValueError("empty plan")
    return str(plan[0].get("table") or ""), str(plan[0].get("key") or "")


def build(cursor: Cursor, conn: Any) -> None:
    """Fresh scratch tables, filled one article per commit, as ingest does."""
    for sql in DROP_SQL + CREATE_SQL:
        cursor.execute(sql)
    conn.commit()
    cursor.execute(ARTICLE_IDS_SQL)
    for (article_id,) in cursor.fetchall():
        cursor.execute(FILL_ARTICLE_SQL, (article_id,))
        cursor.execute(FILL_CHUNKS_SQL, (article_id,))
        conn.commit()


def measure(cursor: Cursor, vector: bytes) -> List[Dict[str, Any]]:
    """Plan and recall of both statements as the tables are now, then the row estimate.

    Every ``EXPLAIN`` runs before anything else touches the tables, so nothing refreshes the
    statistics between the action and the plans.
    """
    plans: Dict[str, List[Dict[str, Any]]] = {}
    for name, (sql, _) in STATEMENTS.items():
        # the EXPLAIN keyword is fixed text in front of a fixed statement; values stay bound
        cursor.execute("EXPLAIN " + sql, statement_params(name, vector))
        plans[name] = plan_rows([d[0] for d in cursor.description or []], cursor.fetchall())
    rows: List[Dict[str, Any]] = []
    for name, (sql, exact_sql) in STATEMENTS.items():
        params = statement_params(name, vector)
        cursor.execute(sql, params)
        found = [tuple(r) for r in cursor.fetchall()]
        cursor.execute(exact_sql, params)
        truth = [tuple(r) for r in cursor.fetchall()]
        table, key = first_read(plans[name])
        rows.append({"statement": name, "first_table": table, "first_key": key,
                     "vector_index": int(uses_vector_index(plans[name])),
                     "recall": round(row_recall(found, truth), 4)})
    cursor.execute(ROWS_ESTIMATE_SQL)
    estimate = plan_rows([d[0] for d in cursor.description or []], cursor.fetchall())
    for row in rows:
        row["estimated_rows"] = int(estimate[0]["rows"])
    return rows


def wait(cursor: Cursor) -> None:
    time.sleep(WAIT_SECONDS)


def read_statistics(cursor: Cursor) -> None:
    cursor.execute(READ_STATISTICS_SQL)
    cursor.fetchall()


def analyze(cursor: Cursor) -> None:
    cursor.execute(ANALYZE_SQL)
    cursor.fetchall()


ACTIONS: Dict[str, Callable[[Cursor], None]] = {
    "wait": wait, "read_statistics": read_statistics, "analyze": analyze}


def run_build(vector: bytes, action: Callable[[Cursor], None]) -> Dict[str, List[Dict[str, Any]]]:
    """One build, measured straight after the load and after the action; the scratch tables are
    dropped afterwards."""
    conn = connect()
    cursor = conn.cursor()
    try:
        build(cursor, conn)
        by_phase = {"before": measure(cursor, vector)}
        action(cursor)
        by_phase["after"] = measure(cursor, vector)
        conn.commit()
        return by_phase
    finally:
        conn.rollback()
        for sql in DROP_SQL:                               # never leave the scratch tables behind
            cursor.execute(sql)
        cursor.close()
        conn.close()


def query_vector() -> bytes:
    conn = connect()
    try:
        with conn.cursor() as cursor:
            cursor.execute(QUERY_VECTOR_SQL, (QUERY_TITLE,))
            row = cursor.fetchone()
            assert row is not None, f"no introduction passage for {QUERY_TITLE!r}: run make setup"
            return bytes(row[0])
    finally:
        conn.close()


def main() -> None:
    out_path = results_path("plan_stats", sys.argv[1] if len(sys.argv) > 1 else None)
    vector = query_vector()
    results: List[Dict[str, Any]] = []
    for run in range(1, RUNS + 1):
        for build_no in range(1, BUILDS + 1):
            for action_name, action in ACTIONS.items():
                for phase, rows in run_build(vector, action).items():
                    for row in rows:
                        out = {"run": run, "build": build_no, "action": action_name,
                               "phase": phase, **row}
                        results.append(out)
                        print(out, flush=True)

    os.makedirs("results", exist_ok=True)
    with open(out_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)
    print("wrote", out_path)


if __name__ == "__main__":
    main()
