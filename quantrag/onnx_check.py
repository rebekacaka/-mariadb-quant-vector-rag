"""Check: does the ONNX export of the model give the same vectors, and the same passages, as
sentence-transformers?

``make search-light`` embeds the question with ``quantrag.onnx_embedding`` (onnxruntime, no
PyTorch), while every stored passage vector and every measured result was made with
sentence-transformers. The light path is only worth offering if it changes nothing a reader would
see, so this measures, on the loaded database:

- ``questions``: the 60 evaluation questions embedded both ways (with the query prefix). The
  smallest cosine similarity and the largest difference in any of the 384 numbers between the two
  vectors; how many questions get exactly the same 10 passages, in the same order, through the
  vector index (``same_top10``), how many get the same 10 in any order (``same_set10``: two
  passages almost the same distance away can swap places when the vector changes in the seventh
  decimal), how many get the same 10 in the same order with an exact scan (``same_exact10``); and
  the median time to
  embed one question with each library, after the models are loaded.
- ``passages``: every stored passage (``chunk_text``, embedded without a prefix, as
  ``quantrag.ingest`` did) embedded again with the ONNX export and compared with its stored vector.

``RUNS`` runs. Writes ``results/onnx_check.csv`` (columns run, part, items, min_cosine,
max_abs_diff, same_top10, same_set10, same_exact10, onnx_ms, st_ms), or ``results/onnx_check_<run>.csv`` with a
run name, and prints each row. Needs both libraries, so ``make onnx-check`` installs
``requirements-onnx.txt`` into ``.venv``.

Usage: .venv/bin/python -m quantrag.onnx_check [run_name]   (or: make onnx-check)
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
from quantrag.embedding import embed, load_model
from quantrag.evaluate import EXACT_SQL, INDEXED_SQL, K
from quantrag.onnx_embedding import OnnxEmbedder, embed_onnx, load_embedder
from quantrag.runs import results_path
from quantrag.search import QUERY_PREFIX, to_binary

RUNS = 2

QUESTIONS_SQL = "SELECT question_text FROM questions ORDER BY question_id"
PASSAGES_SQL = "SELECT chunk_text, embedding FROM chunks ORDER BY chunk_id"


def agreement(a: Sequence[Sequence[float]], b: Sequence[Sequence[float]]) -> Tuple[float, float]:
    """Smallest cosine similarity and largest absolute difference between paired unit vectors."""
    x = np.asarray(a, dtype=np.float64)
    y = np.asarray(b, dtype=np.float64)
    cosine = (x * y).sum(axis=1) / (np.linalg.norm(x, axis=1) * np.linalg.norm(y, axis=1))
    return float(cosine.min()), float(np.abs(x - y).max())


def top10(cursor: Cursor, sql: str, values: List[float]) -> List[int]:
    cursor.execute(sql, (to_binary(cursor, values), K))
    return [int(r[0]) for r in cursor.fetchall()]


def check_questions(cursor: Cursor, run: int, model: Any, onnx: OnnxEmbedder) -> Dict[str, Any]:
    cursor.execute(QUESTIONS_SQL)
    texts = [QUERY_PREFIX + r[0] for r in cursor.fetchall()]
    st_vectors: List[List[float]] = []
    onnx_vectors: List[List[float]] = []
    st_ms: List[float] = []
    onnx_ms: List[float] = []
    for text in texts:                                     # one at a time, as a search embeds
        start = time.perf_counter()
        st_vectors.append([float(x) for x in embed(model, [text])[0]])
        st_ms.append((time.perf_counter() - start) * 1000)
        start = time.perf_counter()
        onnx_vectors.append(embed_onnx(onnx, [text])[0])
        onnx_ms.append((time.perf_counter() - start) * 1000)
    min_cosine, max_diff = agreement(onnx_vectors, st_vectors)
    indexed = [(top10(cursor, INDEXED_SQL, o), top10(cursor, INDEXED_SQL, s))
               for o, s in zip(onnx_vectors, st_vectors)]
    same = sum(a == b for a, b in indexed)
    same_set = sum(set(a) == set(b) for a, b in indexed)
    same_exact = sum(top10(cursor, EXACT_SQL, o) == top10(cursor, EXACT_SQL, s)
                     for o, s in zip(onnx_vectors, st_vectors))
    return {"run": run, "part": "questions", "items": len(texts), "min_cosine": round(min_cosine, 8),
            "max_abs_diff": f"{max_diff:.2e}", "same_top10": same, "same_set10": same_set,
            "same_exact10": same_exact,
            "onnx_ms": round(statistics.median(onnx_ms), 2), "st_ms": round(statistics.median(st_ms), 2)}


def check_passages(cursor: Cursor, run: int, onnx: OnnxEmbedder) -> Dict[str, Any]:
    cursor.execute(PASSAGES_SQL)
    rows = cursor.fetchall()
    stored = [np.frombuffer(r[1], dtype="<f4").tolist() for r in rows]   # VECTOR: float32, little-endian
    start = time.perf_counter()
    again = embed_onnx(onnx, [r[0] for r in rows])
    per_item = (time.perf_counter() - start) * 1000 / len(rows)
    min_cosine, max_diff = agreement(again, stored)
    return {"run": run, "part": "passages", "items": len(rows), "min_cosine": round(min_cosine, 8),
            "max_abs_diff": f"{max_diff:.2e}", "same_top10": "", "same_set10": "", "same_exact10": "",
            "onnx_ms": round(per_item, 2), "st_ms": ""}


def main() -> None:
    run_name: Optional[str] = sys.argv[1] if len(sys.argv) > 1 else None
    out_path = results_path("onnx_check", run_name)
    model = load_model()
    onnx = load_embedder()
    conn = connect()
    cursor = conn.cursor()
    results: List[Dict[str, Any]] = []
    for run in range(1, RUNS + 1):
        for row in (check_questions(cursor, run, model, onnx), check_passages(cursor, run, onnx)):
            results.append(row)
            print(row, flush=True)
    cursor.close()
    conn.close()

    os.makedirs("results", exist_ok=True)
    with open(out_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)
    print("wrote", out_path)


if __name__ == "__main__":
    main()
