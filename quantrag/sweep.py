"""Measure the trade-off between recall and speed as the HNSW search width grows.

``mhnsw_ef_search`` sets how many candidates MariaDB's HNSW index keeps while it walks the graph:
a wider search finds more of the true nearest neighbours but does more work. This script sets it,
for the current session only, to each value in ``EF_VALUES`` (10, 20, 40, 80, 160) and measures,
over all ground-truth questions:

- recall@10 against the exact top 10 (``EXACT_SQL``, computed once at the start), and
- the median time of the indexed query (``INDEXED_SQL``).

Before each timed pass there is an untimed warm-up pass at the same setting, and the whole sweep
is repeated ``RUNS`` = 5 times, so the variation between runs is visible rather than hidden in
an average. Question vectors are converted to MariaDB's binary format once, before any timing.

Whether the server was just restarted matters: right after ``docker compose restart db``, recall
at ef_search 10 and 20 was lower in the first run than in the later ones. Say which case a result
comes from.

Writes ``results/sweep.csv`` (columns run, ef_search, recall, median_ms), or
``results/sweep_<run>.csv`` when a run name is given, and prints each row as it is measured.

Usage: .venv/bin/python -m quantrag.sweep [run_name]   (or: make sweep NAME=repro)
"""

import csv
import os
import statistics
import sys
from typing import Any, Sequence, Tuple

from quantrag.db import connect
from quantrag.embedding import embed, load_model, to_vector_text
from quantrag.evaluate import EXACT_SQL, INDEXED_SQL, K, timed_query
from quantrag.runs import results_path
from quantrag.search import QUERY_PREFIX

EF_VALUES = [10, 20, 40, 80, 160]
RUNS = 5


def chunk_ids(rows: Sequence[Tuple[Any, ...]]) -> set[int]:
    ids : set[int] = set()
    for row in rows:
        ids.add(row[0])
    return ids


# measures the recall vs latency trade-off as we increase mhnsw_ef_search
# runs 5 passes across each ef_search value after a warm-up pass so disk cache does not skew times
def main() -> None:
    # check the run name before the slow model load, so a typo fails at once
    out_path = results_path("sweep", sys.argv[1] if len(sys.argv) > 1 else None)
    model = load_model()
    conn = connect()
    cursor = conn.cursor()

    cursor.execute("SELECT question_text FROM questions ORDER BY question_id")
    texts = []
    for row in cursor.fetchall():
        texts.append(QUERY_PREFIX + row[0])

    raw_vectors = embed(model, texts)
    vectors = []
    for v in raw_vectors:
        cursor.execute("SELECT VEC_FromText(%s)", (to_vector_text(v),))
        vec_row = cursor.fetchone()
        assert vec_row is not None
        vectors.append(vec_row[0])  # convert to binary VECTOR once before timing

    # get the exact top K without the index so we can measure recall at each ef_search
    truth = []
    for vector in vectors:
        rows, _ = timed_query(cursor, EXACT_SQL, (vector, K))
        truth.append(chunk_ids(rows))

    results = []
    for run in range(1, RUNS + 1):
        for ef in EF_VALUES:
            # change mhnsw_ef_search for this session only
            cursor.execute("SET SESSION mhnsw_ef_search = %s", (ef,))

            # warm-up pass so the graph pages are in memory before we record timings
            for vector in vectors:
                timed_query(cursor, INDEXED_SQL, (vector, K))

            recalls = []
            times = []
            for vector, true_ids in zip(vectors, truth):
                rows, ms = timed_query(cursor, INDEXED_SQL, (vector, K))
                found_ids = chunk_ids(rows)
                overlap = found_ids & true_ids
                recalls.append(len(overlap) / K)
                times.append(ms)

            row = {
                "run": run,
                "ef_search": ef,
                "recall": statistics.mean(recalls),
                "median_ms": statistics.median(times),  # median ignores occasional slow outlier queries
            }
            results.append(row)
            print(row)

    cursor.close()
    conn.close()

    os.makedirs("results", exist_ok=True)
    with open(out_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["run", "ef_search", "recall", "median_ms"])
        writer.writeheader()
        writer.writerows(results)


if __name__ == "__main__":
    main()