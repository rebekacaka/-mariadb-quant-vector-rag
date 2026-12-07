"""The scale test again with real text: does it behave like the synthetic copies of ``make scale``?

``quantrag.scale`` grows the table with noisy copies of our 5,103 passage vectors. This experiment
grows it with real passages instead: more Wikipedia articles (``scripts.fetch_scale_corpus``),
chunked exactly as the corpus is (200 words, ``quantrag.chunking``) and embedded with the same
model. Everything else is the same as ``make scale``: the scratch table, its index (``M=6``,
cosine), the 60 questions, the three filters and strategies, ``mhnsw_ef_search`` 20, and the two
values of ``mhnsw_max_cache_size``.

Row ``i`` takes the ``article_id`` and ``word_count`` of corpus passage ``i % 5103``, as the
synthetic copies do, so each filter admits the same share of rows at every size and only the
vectors differ between the two experiments. The filters' categories and links therefore say
nothing about the extra passages' real subjects; this measures the index, not answer quality.

Sizes are ``SIZES``, taken from the corpus passages followed by the extra ones in a fixed shuffled
order (``SEED``), plus every extra passage available. At the largest size the plain search is also
run with a wider ``mhnsw_ef_search`` (``WIDE_EF``). ``RUNS`` runs, each with fresh builds. Sets the
cache as root and restores the default; the real tables are never modified. The extra vectors are
cached in ``data_quant/scale_vectors.npy`` (not committed).

The measured text is committed, compressed, in ``data_quant/scale_pages.jsonl.gz`` (Wikipedia,
CC BY-SA; titles and revisions in ``data_quant/scale_titles.tsv``), so a rerun uses the same words.

Writes ``results/scale_real.csv`` (the columns of ``results/scale.csv`` plus ef_search), or
``results/scale_real_<run>.csv``.

Usage: .venv/bin/python -m quantrag.scale_real [run_name]   (or: make scale-real)
"""

import csv
import gzip
import json
import os
import sys
from typing import Any, Dict, List, Optional

import numpy as np

from quantrag.chunking import chunk_article
from quantrag.db import connect
from quantrag.embedding import embed, load_model, to_vector_text
from quantrag.runs import results_path
from quantrag.scale import (CACHES, DIMENSIONS, DROP_SQL, GET_CACHE_SQL, K_PLAIN, PLAIN_EXACT_SQL,
                            PLAIN_INDEX_SQL, QUESTIONS_SQL, SET_CACHE_DEFAULT_SQL, SET_CACHE_SQL,
                            SOURCE_SQL, TABLESPACE_PATTERN, TABLESPACE_SQL, VECTOR_SQL, fill,
                            mean_recall, measure, scalar, short_share, timed_pass)
from quantrag.search import QUERY_PREFIX

RUNS = 2
SIZES = [5103, 10206, 25515]
WIDE_EF = [160, 640]
SEED = 20261207
MAX_WORDS = 200
PAGES_FILE = "data_quant/scale_pages.jsonl.gz"
VECTORS_FILE = "data_quant/scale_vectors.npy"
SET_EF_SQL = "SET SESSION mhnsw_ef_search = %s"


def sizes_for(available: int, wanted: List[int]) -> List[int]:
    """The wanted sizes that fit, and everything available if that is larger than all of them."""
    sizes = [s for s in wanted if s <= available]
    if not sizes or available > sizes[-1]:
        sizes.append(available)
    return sizes


def extra_vectors() -> np.ndarray:
    """Vectors of the extra articles' passages, in a fixed shuffled order, embedded once."""
    if os.path.exists(VECTORS_FILE):
        return np.load(VECTORS_FILE)
    texts: List[str] = []
    with gzip.open(PAGES_FILE, "rt", encoding="utf-8") as f:
        for line in f:
            page = json.loads(line)
            texts += [c["text"] for c in chunk_article(page["title"], page["text"], MAX_WORDS)]
    order = np.random.default_rng(SEED).permutation(len(texts))
    model = load_model()
    print("embedding", len(texts), "passages", flush=True)
    vectors = np.asarray(embed(model, [texts[i] for i in order]), dtype="<f4")
    np.save(VECTORS_FILE, vectors)
    return vectors


def main() -> None:
    out_path = results_path("scale_real", sys.argv[1] if len(sys.argv) > 1 else None)
    extra = extra_vectors()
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
        corpus = np.vstack([np.frombuffer(bytes(r[2]), dtype="<f4") for r in source])
        assert corpus.shape[1] == DIMENSIONS and extra.shape[1] == DIMENSIONS
        vectors = np.vstack([corpus, extra]).astype("<f4")
        cursor.execute(QUESTIONS_SQL)
        texts = [QUERY_PREFIX + str(r[0]) for r in cursor.fetchall()]
        questions: List[bytes] = [bytes(scalar(cursor, VECTOR_SQL, (to_vector_text(v),)))
                                  for v in embed(model, texts)]
        sizes = sizes_for(len(vectors), SIZES)

        for run in range(1, RUNS + 1):
            for cache, cache_bytes in CACHES.items():
                if cache_bytes is None:
                    admin_cursor.execute(SET_CACHE_DEFAULT_SQL)
                else:
                    admin_cursor.execute(SET_CACHE_SQL, (cache_bytes,))
                actual = int(scalar(admin_cursor, GET_CACHE_SQL))
                for size in sizes:
                    insert_s = fill(cursor, conn, articles, words, vectors[:size])
                    index_mb = round(int(scalar(admin_cursor, TABLESPACE_SQL,
                                                (TABLESPACE_PATTERN,))) / 1e6, 1)
                    common: Dict[str, Any] = {
                        "run": run, "cache": cache, "cache_bytes": actual, "rows": size,
                        "insert_s": round(insert_s, 2), "index_mb": index_mb}
                    rows = [{**common, "ef_search": 20, **r} for r in measure(cursor, questions)]
                    if size == sizes[-1]:
                        plain = [(v, K_PLAIN) for v in questions]
                        truth, _ = timed_pass(cursor, PLAIN_EXACT_SQL, plain)
                        for ef in WIDE_EF:
                            cursor.execute(SET_EF_SQL, (ef,))
                            found, ms = timed_pass(cursor, PLAIN_INDEX_SQL, plain)
                            rows.append({**common, "ef_search": ef, "filter": "none",
                                         "selectivity": 1.0, "strategy": "index", "candidates": "",
                                         "uses_index": 1,
                                         "recall": round(mean_recall(found, truth), 4),
                                         "short": round(short_share(found, K_PLAIN), 4),
                                         "median_ms": round(ms, 3)})
                        cursor.execute(SET_EF_SQL, (20,))
                    for row in rows:
                        results.append(row)
                        print(row, flush=True)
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
