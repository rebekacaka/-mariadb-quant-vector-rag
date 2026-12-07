"""Experiment: can a search find passages that another session inserted while it was reading?

MariaDB keeps the HNSW graph of a table in a cache shared by all sessions
(``mhnsw_max_cache_size``). While writing the two-session tests (``tests/test_db.py``) we saw that
when a session reads through the vector index inside a REPEATABLE READ transaction (InnoDB's
default level) and another session inserts and commits passages meanwhile, those passages are then
missing from index searches, in every session, even new ones, until the table is flushed. The rows
are there: the exact scan finds them. Under READ COMMITTED they are found at once. That table has
31 rows; this measures whether an insert is lost that way on the full corpus. Its reader searches
only before the insert, and the loss does not appear: ``quantrag.concurrency_size`` later showed
that it takes a second search by the reader after the writer's commit.

Each condition is a fresh build in the scratch tables of ``quantrag.deletes`` (``articles_build``,
``chunks_build``), loaded without the passages of the 20 articles whose id is a multiple of 10. A
writer session then inserts those 434 passages and commits:

- ``alone``: no other session is open.
- ``reader_repeatable_read``: a reader at REPEATABLE READ has started a transaction and searched
  through the index before the insert, and commits after it.
- ``reader_read_committed``: the same reader at READ COMMITTED.
- ``repeatable_read_flushed``: as ``reader_repeatable_read``, then ``FLUSH TABLES chunks_build``
  (over the root connection: FLUSH needs the RELOAD privilege, which the application user lacks).

Then, from a new session at ``mhnsw_ef_search`` 20, each inserted passage is searched with its own
vector: ``found`` counts those that come back among the 10 nearest through the index, ``exact``
those that come back with the index switched off (the rows are visible either way). Recall@10 of
the 60 questions against the exact top 10 is measured as well. ``BUILDS`` builds per condition per
run, ``RUNS`` runs; the scratch tables are dropped at the end.

Writes ``results/concurrency.csv`` (columns run, build, condition, inserted, found, exact, recall),
or ``results/concurrency_<run>.csv`` with a run name, and prints each row.

Usage: .venv/bin/python -m quantrag.concurrency [run_name]   (or: make concurrency)
"""

import csv
import os
import sys
from typing import Any, Dict, List, Optional, Tuple

from pymysql.connections import Connection
from pymysql.cursors import Cursor

from quantrag.builds import SET_EF_SQL, load_questions
from quantrag.db import connect
from quantrag.deletes import CREATE_SQL, DROP_SQL, EVERY, EXACT_SQL, INDEXED_SQL, score
from quantrag.embedding import load_model
from quantrag.evaluate import K
from quantrag.runs import results_path

BUILDS = 3
RUNS = 2
EF = 20

FILL_SQL = ["INSERT INTO articles_build SELECT * FROM articles",
            "INSERT INTO chunks_build SELECT * FROM chunks WHERE MOD(article_id, %s) <> 0"]
INSERT_SQL = "INSERT INTO chunks_build SELECT * FROM chunks WHERE MOD(article_id, %s) = 0"
INSERTED_SQL = "SELECT chunk_id, embedding FROM chunks_build WHERE MOD(article_id, %s) = 0"
ISOLATION_SQL = {"REPEATABLE READ": "SET SESSION TRANSACTION ISOLATION LEVEL REPEATABLE READ",
                 "READ COMMITTED": "SET SESSION TRANSACTION ISOLATION LEVEL READ COMMITTED"}
FLUSH_SQL = "FLUSH TABLES chunks_build"

# condition -> (isolation level of the overlapping reader or None, flush afterwards)
CONDITIONS: Dict[str, Tuple[Optional[str], bool]] = {
    "alone": (None, False),
    "reader_repeatable_read": ("REPEATABLE READ", False),
    "reader_read_committed": ("READ COMMITTED", False),
    "repeatable_read_flushed": ("REPEATABLE READ", True)}


def open_reader(level: str, probe: bytes) -> Connection:
    """A session that has started a transaction at ``level`` and searched through the index."""
    reader = connect()
    with reader.cursor() as cur:
        cur.execute(ISOLATION_SQL[level])
        reader.begin()
        cur.execute(INDEXED_SQL, (probe, K))
        cur.fetchall()
    return reader


def flush() -> None:
    admin = connect(admin=True)
    with admin.cursor() as cur:                           # connects to MARIADB_DATABASE, like the rest
        cur.execute(FLUSH_SQL)
    admin.close()


def self_found(cursor: Cursor) -> Tuple[int, int, int]:
    """Inserted passages, how many find themselves among the 10 nearest through the index, and how
    many with the index off."""
    cursor.execute(INSERTED_SQL, (EVERY,))
    inserted = cursor.fetchall()
    found = exact = 0
    for chunk_id, vector in inserted:
        cursor.execute(INDEXED_SQL, (vector, K))
        found += chunk_id in [r[0] for r in cursor.fetchall()]
        cursor.execute(EXACT_SQL, (vector, K))
        exact += chunk_id in [r[0] for r in cursor.fetchall()]
    return len(inserted), found, exact


def build_insert_score(level: Optional[str], flushed: bool,
                       vectors: List[bytes]) -> Tuple[int, int, int, float]:
    writer = connect()
    cursor = writer.cursor()
    reader: Optional[Connection] = None
    try:
        for sql in DROP_SQL + CREATE_SQL:
            cursor.execute(sql)
        cursor.execute(FILL_SQL[0])
        cursor.execute(FILL_SQL[1], (EVERY,))
        writer.commit()
        if level is not None:
            reader = open_reader(level, vectors[0])
        cursor.execute(INSERT_SQL, (EVERY,))
        writer.commit()
        if reader is not None:
            reader.commit()
            reader.close()
            reader = None
        if flushed:
            flush()
        checker = connect()                                # a new session reads the result
        with checker.cursor() as check:
            check.execute(SET_EF_SQL, (EF,))
            inserted, found, exact = self_found(check)
            recall = score(check, vectors)["recall"]
        checker.close()
        return inserted, found, exact, recall
    finally:
        if reader is not None:
            reader.close()
        writer.rollback()
        for sql in DROP_SQL:                               # never leave the scratch tables behind
            cursor.execute(sql)
        cursor.close()
        writer.close()


def main() -> None:
    run_name: Optional[str] = sys.argv[1] if len(sys.argv) > 1 else None
    out_path = results_path("concurrency", run_name)
    vectors = [question[0] for question in load_questions(load_model())]

    results: List[Dict[str, Any]] = []
    for run in range(1, RUNS + 1):
        for build in range(1, BUILDS + 1):
            for name, (level, flushed) in CONDITIONS.items():
                inserted, found, exact, recall = build_insert_score(level, flushed, vectors)
                row = {"run": run, "build": build, "condition": name, "inserted": inserted,
                       "found": found, "exact": exact, "recall": round(recall, 4)}
                results.append(row)
                print(row, flush=True)

    os.makedirs("results", exist_ok=True)
    with open(out_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)
    print("wrote", out_path)


if __name__ == "__main__":
    main()
