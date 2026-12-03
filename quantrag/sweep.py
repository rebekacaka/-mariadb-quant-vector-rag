import csv
import os
import statistics
from typing import Any, Sequence, Tuple

from quantrag.db import connect
from quantrag.embedding import embed, load_model, to_vector_text
from quantrag.evaluate import EXACT_SQL, INDEXED_SQL, K, timed_query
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
    with open("results/sweep.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["run", "ef_search", "recall", "median_ms"])
        writer.writeheader()
        writer.writerows(results)


if __name__ == "__main__":
    main()