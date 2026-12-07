"""Experiment: at which table size does an overlapping reader make a new passage go missing?

On the 31-row test table, a passage inserted and committed while another session held a REPEATABLE
READ transaction (InnoDB's default level) with the vector index open stayed missing from searches
through the index, in every session, until ``FLUSH TABLES``. ``quantrag.concurrency`` did not see
that on the full corpus. This experiment walks the sizes in between.

Each trial is a fresh build in the scratch tables of ``quantrag.deletes``: the first ``SIZES``
passages of the corpus. A copy of one of them (the same vector, a new row) is then inserted and
committed by a writer, under these conditions:

- ``alone``: no other session.
- ``repeatable_read_before``: a reader at REPEATABLE READ searched through the index for that
  vector inside a transaction before the insert, and commits after it.
- ``repeatable_read_again``: the same reader also searches a second time after the writer's commit,
  still inside its transaction, as the two-session test does.
- ``read_committed_again``: as ``repeatable_read_again`` at READ COMMITTED.
- ``repeatable_read_again_flushed``: as ``repeatable_read_again``, then ``FLUSH TABLES
  chunks_build`` over the root connection (FLUSH needs the RELOAD privilege).

Then a new session searches for the vector: ``found`` counts the trials where the new row is among
the 10 nearest through the index, ``exact`` with the index switched off.
``TRIALS`` trials per size and condition, each copying another passage, in ``RUNS`` runs; the
scratch tables are dropped at the end.

Writes ``results/concurrency_size.csv`` (columns run, size, condition, trials, found, exact), or
``results/concurrency_size_<run>.csv`` with a run name, and prints each row.

Usage: .venv/bin/python -m quantrag.concurrency_size [run_name]   (or: make concurrency-size)
"""

import csv
import os
import sys
from typing import Any, Dict, List, Optional, Tuple

from pymysql.connections import Connection

from quantrag.db import connect
from quantrag.runs import results_path

RUNS = 2
TRIALS = 10
SIZES = [30, 100, 300, 1000, 5103]
# condition -> (reader's isolation level or None, does it search again after the commit, flush)
CONDITIONS: Dict[str, Tuple[Optional[str], bool, bool]] = {
    "alone": (None, False, False),
    "repeatable_read_before": ("REPEATABLE READ", False, False),
    "repeatable_read_again": ("REPEATABLE READ", True, False),
    "read_committed_again": ("READ COMMITTED", True, False),
    "repeatable_read_again_flushed": ("REPEATABLE READ", True, True)}

FILL_ARTICLES_SQL = "INSERT INTO articles_build SELECT * FROM articles"
FILL_CHUNKS_SQL = "INSERT INTO chunks_build SELECT * FROM chunks ORDER BY chunk_id LIMIT %s"
SOURCE_SQL = "SELECT chunk_id, embedding FROM chunks_build ORDER BY chunk_id LIMIT 1 OFFSET %s"
# chunk_index is shifted far past any real position: (article_id, chunk_index) is unique
COPY_SQL = ("INSERT INTO chunks_build (article_id, section, word_count, chunk_text, chunk_index, "
            "embedding) SELECT article_id, section, word_count, chunk_text, chunk_index + 100000, "
            "embedding FROM chunks_build WHERE chunk_id = %s")


def offsets(size: int, trials: int) -> List[int]:
    """``trials`` positions spread evenly over a table of ``size`` rows."""
    if size < trials:
        raise ValueError("the table must have at least one row per trial")
    return [i * size // trials for i in range(trials)]


def trial(size: int, offset: int, level: Optional[str], again: bool,
          flushed: bool) -> Tuple[bool, bool]:
    """(found through the index, found by the exact scan) for one inserted copy."""
    # imported here: these modules load the embedding model's library, which the unit tests of
    # this module's pure logic do not need
    from quantrag.concurrency import flush, open_reader
    from quantrag.deletes import CREATE_SQL, DROP_SQL, EXACT_SQL, INDEXED_SQL
    from quantrag.evaluate import K

    writer = connect()
    cursor = writer.cursor()
    reader: Optional[Connection] = None
    try:
        for sql in DROP_SQL + CREATE_SQL:
            cursor.execute(sql)
        cursor.execute(FILL_ARTICLES_SQL)
        cursor.execute(FILL_CHUNKS_SQL, (size,))
        writer.commit()
        cursor.execute(SOURCE_SQL, (offset,))
        row = cursor.fetchone()
        assert row is not None
        source_id, vector = int(row[0]), bytes(row[1])
        if level is not None:
            reader = open_reader(level, vector)
        cursor.execute(COPY_SQL, (source_id,))
        new_id = int(cursor.lastrowid or 0)
        writer.commit()
        if reader is not None:
            if again:
                with reader.cursor() as read:
                    read.execute(INDEXED_SQL, (vector, K))
                    read.fetchall()
            reader.commit()
            reader.close()
            reader = None
        if flushed:
            flush()
        checker = connect()                                # a new session reads the result
        with checker.cursor() as check:
            check.execute(INDEXED_SQL, (vector, K))
            indexed = new_id in [r[0] for r in check.fetchall()]
            check.execute(EXACT_SQL, (vector, K))
            exact = new_id in [r[0] for r in check.fetchall()]
        checker.close()
        return indexed, exact
    finally:
        if reader is not None:
            reader.close()
        writer.rollback()
        for sql in DROP_SQL:                               # never leave the scratch tables behind
            cursor.execute(sql)
        cursor.close()
        writer.close()


def main() -> None:
    out_path = results_path("concurrency_size", sys.argv[1] if len(sys.argv) > 1 else None)
    results: List[Dict[str, Any]] = []
    for run in range(1, RUNS + 1):
        for size in SIZES:
            for name, (level, again, flushed) in CONDITIONS.items():
                outcomes = [trial(size, offset, level, again, flushed) for offset in offsets(size, TRIALS)]
                row = {"run": run, "size": size, "condition": name, "trials": len(outcomes),
                       "found": sum(i for i, _ in outcomes), "exact": sum(e for _, e in outcomes)}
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
