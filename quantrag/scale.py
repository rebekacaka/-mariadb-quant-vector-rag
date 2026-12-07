"""Experiment: do the headline results hold with 20 times more vectors?

Our corpus has 5,103 passages. At that size an expert can fairly ask whether the findings are
general or an effect of a small table: whether MariaDB still reads the vector index in distance
order under a filter and keeps recall@5 = 1.000, whether "take the N nearest, then filter" still
loses rows, and what happens to recall and time without a filter. The corpus itself is fixed, because
changing it would invalidate every measured result, so here the table is grown with synthetic
passages; ``quantrag.scale_real`` repeats the test with real extra text in a scratch table.

Growth: each real passage keeps its article, length and vector, and gets ``copies - 1`` synthetic
neighbours: its vector plus Gaussian noise of norm about ``NOISE``, normalised again (cosine
similarity to the original about 0.89, about as close as a real passage's nearest neighbour).
Copies inherit the article and ``word_count``, so every filter admits the same share of rows at
every size. ``COPIES`` = 1, 2, 5 and 20 gives 5,103 to 102,060 rows. The noise has a fixed seed.

Each size is built and measured twice per run, under two values of ``mhnsw_max_cache_size``
(``CACHES``): the server default, 16 MiB, and 1 GiB. The graph of 5,103 vectors fits the default
(13.6 MB on disk); larger ones do not, and a first trial showed recall under a filter falling as
soon as the graph outgrew it. The setting is global, so it is changed with ``SET GLOBAL`` as
``root`` before the table is built, and set back to the default at the end, also after an error.

For each size and run: a fresh scratch table ``chunks_scale`` with the schema's vector index
(``M=6``, cosine) and B-tree indexes, filled in batches, then ``ANALYZE TABLE`` (FINDINGS.md
section 5: without it the optimizer plans with the statistics of the first batch). Then, with the
server's defaults (``mhnsw_ef_search`` 20, ``mhnsw_max_cache_size`` as configured):

- ``none``: the 10 nearest through the index and by exact scan; recall@10 and median times;
- three filters, the project's own statement shapes (``queries.FILTERED_*``) on the scratch table:
  ``risk`` (category), ``words>=150`` and ``linked from Market microstructure`` (the most
  selective of ``quantrag.filters``). Strategies: ``index`` (filter in the statement), and
  ``oversample`` with 20 and 100 candidates; recall@5 against the exact filtered top 5, the share
  of short results, and whether the ``index`` plan uses the vector index (``EXPLAIN``).

Times: one untimed warm-up pass over the 60 questions, then a timed pass; medians. Also recorded:
the insert time, and the size of the hidden HNSW tablespace, read as ``root`` because
``INNODB_SYS_TABLESPACES`` is a server-wide view (``quantrag.db.connect(admin=True)``).
``RUNS`` runs, each with fresh builds. The real tables are never modified.

Limits: synthetic neighbours are not real text. They make the table denser around each real
passage, which is a harder case for the graph than more varied real text would be, and the
questions' correct articles have proportionally more passages. The findings concern the index and
the plans, not answer quality, so no hit rates are reported.

Writes ``results/scale.csv`` (columns run, cache, cache_bytes, copies, rows, insert_s, index_mb,
filter, selectivity,
strategy, candidates, uses_index, recall, short, median_ms), or ``results/scale_<run>.csv``.

Usage: .venv/bin/python -m quantrag.scale [run_name]   (or: make scale)
"""

import csv
import os
import statistics
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from pymysql.cursors import Cursor

from quantrag.db import connect
from quantrag.embedding import embed, load_model, to_vector_text
from quantrag.metrics import overlap_recall
from quantrag.queries import plan_rows, uses_vector_index
from quantrag.runs import results_path
from quantrag.search import QUERY_PREFIX

RUNS = 2
COPIES = [1, 2, 5, 20]
NOISE = 0.5
SEED = 20261207
K_PLAIN = 10
K_FILTERED = 5
OVERSAMPLE = [20, 100]
BATCH = 1000
# mhnsw_max_cache_size per condition, in bytes; None restores the server default (16 MiB)
CACHES: Dict[str, Optional[int]] = {"default": None, "1GiB": 1024 ** 3}
SET_CACHE_SQL = "SET GLOBAL mhnsw_max_cache_size = %s"
SET_CACHE_DEFAULT_SQL = "SET GLOBAL mhnsw_max_cache_size = DEFAULT"
GET_CACHE_SQL = "SELECT @@GLOBAL.mhnsw_max_cache_size"
DIMENSIONS = 384

# name: (category, minimum words, linked from): the three bound values of the filtered statements
FILTERS: Dict[str, Tuple[Optional[str], Optional[int], Optional[str]]] = {
    "risk": ("risk", None, None),
    "words>=150": (None, 150, None),
    "linked from Market microstructure": (None, None, "Market microstructure"),
}

SOURCE_SQL = "SELECT article_id, word_count, embedding FROM chunks ORDER BY chunk_id"
QUESTIONS_SQL = "SELECT question_text FROM questions ORDER BY question_id"
VECTOR_SQL = "SELECT VEC_FromText(%s)"
DROP_SQL = "DROP TABLE IF EXISTS chunks_scale"
CREATE_SQL = """
CREATE TABLE chunks_scale (
  chunk_id   INT AUTO_INCREMENT PRIMARY KEY,
  article_id INT NOT NULL,
  word_count INT NOT NULL,
  embedding  VECTOR(384) NOT NULL,
  KEY (article_id),
  KEY (word_count),
  VECTOR INDEX (embedding) M=6 DISTANCE=COSINE
)
"""
INSERT_SQL = "INSERT INTO chunks_scale (article_id, word_count, embedding) VALUES (%s, %s, %s)"
ANALYZE_SQL = "ANALYZE TABLE chunks_scale"
# the hidden tablespace(s) of the scratch table's vector index, named <db>/chunks_scale#i#<n>
TABLESPACE_SQL = """
SELECT COALESCE(SUM(FILE_SIZE), 0) FROM information_schema.INNODB_SYS_TABLESPACES
WHERE NAME LIKE CONCAT(DATABASE(), %s)
"""
TABLESPACE_PATTERN = "/chunks_scale#i#%"

PLAIN_INDEX_SQL = ("SELECT chunk_id FROM chunks_scale "
                   "ORDER BY VEC_DISTANCE_COSINE(embedding, %s) LIMIT %s")
PLAIN_EXACT_SQL = ("SELECT chunk_id FROM chunks_scale IGNORE INDEX (embedding) "
                   "ORDER BY VEC_DISTANCE_COSINE(embedding, %s) LIMIT %s")
# queries.FILTERED_INDEX_SQL, FILTERED_EXACT_SQL and FILTERED_OVERSAMPLE_SQL on the scratch table,
# selecting only the id
_FILTER_WHERE = """
WHERE (%s IS NULL OR a.category = %s)
  AND (%s IS NULL OR c.word_count >= %s)
  AND (%s IS NULL OR EXISTS (SELECT 1 FROM article_links l
                             JOIN articles s ON s.article_id = l.from_article_id
                             WHERE s.title = %s AND l.to_article_id = c.article_id))
"""
FILTERED_INDEX_SQL = """
SELECT c.chunk_id, VEC_DISTANCE_COSINE(c.embedding, %s) AS distance
FROM chunks_scale c
JOIN articles a ON a.article_id = c.article_id
WHERE (%s IS NULL OR a.category = %s)
  AND (%s IS NULL OR c.word_count >= %s)
  AND (%s IS NULL OR EXISTS (SELECT 1 FROM article_links l
                             JOIN articles s ON s.article_id = l.from_article_id
                             WHERE s.title = %s AND l.to_article_id = c.article_id))
ORDER BY distance
LIMIT %s
"""
FILTERED_EXACT_SQL = """
SELECT c.chunk_id, VEC_DISTANCE_COSINE(c.embedding, %s) AS distance
FROM chunks_scale c IGNORE INDEX (embedding)
JOIN articles a ON a.article_id = c.article_id
WHERE (%s IS NULL OR a.category = %s)
  AND (%s IS NULL OR c.word_count >= %s)
  AND (%s IS NULL OR EXISTS (SELECT 1 FROM article_links l
                             JOIN articles s ON s.article_id = l.from_article_id
                             WHERE s.title = %s AND l.to_article_id = c.article_id))
ORDER BY distance
LIMIT %s
"""
FILTERED_OVERSAMPLE_SQL = """
SELECT n.chunk_id, n.distance
FROM (
    SELECT chunk_id, article_id, word_count, VEC_DISTANCE_COSINE(embedding, %s) AS distance
    FROM chunks_scale
    ORDER BY distance
    LIMIT %s
) AS n
JOIN articles a ON a.article_id = n.article_id
WHERE (%s IS NULL OR a.category = %s)
  AND (%s IS NULL OR n.word_count >= %s)
  AND (%s IS NULL OR EXISTS (SELECT 1 FROM article_links l
                             JOIN articles s ON s.article_id = l.from_article_id
                             WHERE s.title = %s AND l.to_article_id = n.article_id))
ORDER BY n.distance
LIMIT %s
"""
ADMITTED_SQL = """
SELECT COUNT(*) FROM chunks_scale c JOIN articles a ON a.article_id = c.article_id
""" + _FILTER_WHERE
TOTAL_SQL = "SELECT COUNT(*) FROM chunks_scale"


def scalar(cursor: Cursor, sql: str, params: Any = None) -> Any:
    """The first column of the first row of a statement."""
    cursor.execute(sql, params)
    row = cursor.fetchone()
    assert row is not None, sql
    return row[0]


def filter_values(flt: Tuple[Optional[str], Optional[int], Optional[str]]) -> Tuple[Any, ...]:
    """The six bound values of the three ``(%s IS NULL OR ...)`` predicates."""
    category, min_words, linked_from = flt
    return (category, category, min_words, min_words, linked_from, linked_from)


def grow(vectors: np.ndarray, copies: int, rng: np.random.Generator) -> np.ndarray:
    """The original unit vectors followed by ``copies - 1`` noisy, renormalised copies of each.

    Noise per dimension has standard deviation ``NOISE / sqrt(d)``, so its norm is about
    ``NOISE`` and a copy's cosine similarity to its original is about ``1 / sqrt(1 + NOISE**2)``.
    """
    if copies < 1:
        raise ValueError("copies must be at least 1")
    parts = [vectors]
    for _ in range(copies - 1):
        noisy = vectors + rng.normal(0.0, NOISE / np.sqrt(vectors.shape[1]), vectors.shape)
        parts.append(noisy / np.linalg.norm(noisy, axis=1, keepdims=True))
    return np.vstack(parts).astype("<f4")


def short_share(results: Sequence[Sequence[int]], k: int) -> float:
    """Share of result lists with fewer than ``k`` rows."""
    return sum(1 for r in results if len(r) < k) / len(results) if results else 0.0


def mean_recall(found: Sequence[Sequence[int]], truth: Sequence[Sequence[int]]) -> float:
    """Mean ``overlap_recall`` over the questions; a short result counts its missing rows."""
    return statistics.mean(overlap_recall(f, t) for f, t in zip(found, truth))


def timed_pass(cursor: Cursor, sql: str, params: Sequence[Tuple[Any, ...]]) -> Tuple[List[List[int]], float]:
    """One untimed warm-up pass, then a timed one: (ids per question, median ms)."""
    for p in params:
        cursor.execute(sql, p)
        cursor.fetchall()
    ids: List[List[int]] = []
    times: List[float] = []
    for p in params:
        start = time.perf_counter()
        cursor.execute(sql, p)
        rows = cursor.fetchall()
        times.append((time.perf_counter() - start) * 1000)
        ids.append([int(r[0]) for r in rows])
    return ids, statistics.median(times)


def fill(cursor: Cursor, conn: Any, articles: Sequence[int], words: Sequence[int],
         vectors: np.ndarray) -> float:
    """A fresh scratch table holding the rows; returns the insert time in seconds."""
    cursor.execute(DROP_SQL)
    cursor.execute(CREATE_SQL)
    n = len(articles)
    start = time.perf_counter()
    for first in range(0, len(vectors), BATCH):
        rows = [(articles[i % n], words[i % n], vectors[i].tobytes())
                for i in range(first, min(first + BATCH, len(vectors)))]
        cursor.executemany(INSERT_SQL, rows)
        conn.commit()
    seconds = time.perf_counter() - start
    cursor.execute(ANALYZE_SQL)
    cursor.fetchall()
    return seconds


def measure(cursor: Cursor, question_vectors: Sequence[bytes]) -> List[Dict[str, Any]]:
    """Every strategy for no filter and each filter, on the table as it is now."""
    rows: List[Dict[str, Any]] = []
    total = int(scalar(cursor, TOTAL_SQL))

    plain = [(v, K_PLAIN) for v in question_vectors]
    truth, exact_ms = timed_pass(cursor, PLAIN_EXACT_SQL, plain)
    found, index_ms = timed_pass(cursor, PLAIN_INDEX_SQL, plain)
    cursor.execute("EXPLAIN " + PLAIN_INDEX_SQL, plain[0])
    plan = plan_rows([d[0] for d in cursor.description or []], cursor.fetchall())
    for strategy, ids, ms, uses in (("exact", truth, exact_ms, 0),
                                    ("index", found, index_ms, int(uses_vector_index(plan)))):
        rows.append({"filter": "none", "selectivity": 1.0, "strategy": strategy, "candidates": "",
                     "uses_index": uses, "recall": round(mean_recall(ids, truth), 4),
                     "short": round(short_share(ids, K_PLAIN), 4), "median_ms": round(ms, 3)})

    for name, flt in FILTERS.items():
        values = filter_values(flt)
        selectivity = round(int(scalar(cursor, ADMITTED_SQL, values)) / total, 4)
        params = [(v,) + values + (K_FILTERED,) for v in question_vectors]
        truth, exact_ms = timed_pass(cursor, FILTERED_EXACT_SQL, params)
        # the EXPLAIN keyword is fixed text in front of a fixed statement; values stay bound
        cursor.execute("EXPLAIN " + FILTERED_INDEX_SQL, params[0])
        plan = plan_rows([d[0] for d in cursor.description or []], cursor.fetchall())
        found, index_ms = timed_pass(cursor, FILTERED_INDEX_SQL, params)
        measured: List[Tuple[str, Any, List[List[int]], float, int]] = [
            ("exact", "", truth, exact_ms, 0),
            ("index", "", found, index_ms, int(uses_vector_index(plan)))]
        for candidates in OVERSAMPLE:
            over = [(v, candidates) + values + (K_FILTERED,) for v in question_vectors]
            ids, ms = timed_pass(cursor, FILTERED_OVERSAMPLE_SQL, over)
            measured.append(("oversample", candidates, ids, ms, 1))
        for strategy, candidates, ids, ms, uses in measured:
            rows.append({"filter": name, "selectivity": selectivity, "strategy": strategy,
                         "candidates": candidates, "uses_index": uses,
                         "recall": round(mean_recall(ids, truth), 4),
                         "short": round(short_share(ids, K_FILTERED), 4),
                         "median_ms": round(ms, 3)})
    return rows


def main() -> None:
    out_path = results_path("scale", sys.argv[1] if len(sys.argv) > 1 else None)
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

        for run in range(1, RUNS + 1):
            for cache, cache_bytes in CACHES.items():
                if cache_bytes is None:
                    admin_cursor.execute(SET_CACHE_DEFAULT_SQL)
                else:
                    admin_cursor.execute(SET_CACHE_SQL, (cache_bytes,))
                actual_cache = int(scalar(admin_cursor, GET_CACHE_SQL))
                for copies in COPIES:
                    rng = np.random.default_rng(SEED + copies)    # the same rows in every run
                    grown = grow(vectors, copies, rng)
                    insert_s = fill(cursor, conn, articles, words, grown)
                    index_mb = round(int(scalar(admin_cursor, TABLESPACE_SQL,
                                                (TABLESPACE_PATTERN,))) / 1e6, 1)
                    for row in measure(cursor, question_vectors):
                        out = {"run": run, "cache": cache, "cache_bytes": actual_cache,
                               "copies": copies, "rows": len(grown),
                               "insert_s": round(insert_s, 2), "index_mb": index_mb, **row}
                        results.append(out)
                        print(out, flush=True)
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
