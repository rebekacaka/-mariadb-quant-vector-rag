"""Experiment E-5: does a denser HNSW graph (larger ``M``) buy recall, and at what cost?

``M`` is the number of links each node of MariaDB's HNSW graph keeps per layer
(``VECTOR INDEX ... M=6``; the server default is 6). More links make the graph easier to navigate,
so a search finds more of the true neighbours, but every insert has to choose and store more links,
and the index grows. This script measures that trade-off for M = 6, 16 and 32.

Because every build of the index is a different graph (experiment E-13, ``quantrag.builds``), one
build per ``M`` would mix the effect of ``M`` with the luck of the build. So each ``M`` is built
``BUILDS`` times per run, ``RUNS`` runs, exactly as E-13 builds: a scratch table
``CREATE TABLE chunks_build LIKE chunks``, its still-empty vector index replaced by one with the
chosen ``M``, then ``INSERT ... SELECT * FROM chunks`` over a new connection. The real ``chunks``
table (``M=6``) is never altered, so nothing has to be restored afterwards.

We chose this over the original plan (alter ``chunks`` for each ``M`` and restore ``M=6`` at the
end, one build each), because E-13 showed one build per setting cannot separate ``M`` from build
noise, at the cost of copying the 5,103 rows once per build (ADR-19).

Per build: the insert time with the index (``load_s``), the size of the HNSW tablespace, and, for
``mhnsw_ef_search`` 10, 20, 40 and 80, recall@10 against the exact top 10, hit@5, and the median
query time (after an untimed warm-up pass).

Writes ``results/m_sweep.csv`` (columns run, build, m, ef_search, recall, hit5, median_ms, load_s,
index_bytes), or ``results/m_sweep_<run>.csv`` with a run name, and prints the mean recall per
(M, ef) with its range across builds.

Usage: .venv/bin/python -m quantrag.m_sweep [run_name]   (or: make m-sweep)
"""

import csv
import os
import sys
from typing import Any, Dict, List

from quantrag.builds import build_and_score, load_questions
from quantrag.embedding import load_model
from quantrag.metrics import spread
from quantrag.runs import results_path

BUILDS = 5
RUNS = 2
EF_VALUES = [10, 20, 40, 80]

# one fixed statement per M, run on the empty scratch table; M is not taken from user input
INDEX_DDL_BY_M: Dict[int, str] = {
    6: "ALTER TABLE chunks_build DROP INDEX embedding, ADD VECTOR INDEX (embedding) M=6 DISTANCE=COSINE",
    16: "ALTER TABLE chunks_build DROP INDEX embedding, ADD VECTOR INDEX (embedding) M=16 DISTANCE=COSINE",
    32: "ALTER TABLE chunks_build DROP INDEX embedding, ADD VECTOR INDEX (embedding) M=32 DISTANCE=COSINE",
}


def main() -> None:
    out_path = results_path("m_sweep", sys.argv[1] if len(sys.argv) > 1 else None)
    questions = load_questions(load_model())

    results: List[Dict[str, Any]] = []
    for run in range(1, RUNS + 1):
        for m, ddl in INDEX_DDL_BY_M.items():
            for build in range(1, BUILDS + 1):
                load_s, index_bytes, scores = build_and_score(questions, ddl, EF_VALUES)
                for ef in EF_VALUES:
                    row = {"run": run, "build": build, "m": m, "ef_search": ef,
                           "recall": round(scores[ef]["recall"], 4),
                           "hit5": round(scores[ef]["hit5"], 4),
                           "median_ms": round(scores[ef]["median_ms"], 3),
                           "load_s": round(load_s, 3), "index_bytes": index_bytes}
                    results.append(row)
                    print(row)

    os.makedirs("results", exist_ok=True)
    with open(out_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)

    print(f"across {RUNS * BUILDS} builds per M:")
    for m in INDEX_DDL_BY_M:
        group = [r for r in results if r["m"] == m]
        load = spread([r["load_s"] for r in group if r["ef_search"] == EF_VALUES[0]])
        size = spread([float(r["index_bytes"]) for r in group if r["ef_search"] == EF_VALUES[0]])
        print(f"  M={m:2} load_s mean={load['mean']:.2f} index_MB={size['mean'] / 1e6:.1f}")
        for ef in EF_VALUES:
            s = spread([r["recall"] for r in group if r["ef_search"] == ef])
            t = spread([r["median_ms"] for r in group if r["ef_search"] == ef])
            print(f"    ef={ef:3} recall mean={s['mean']:.3f} min={s['min']:.3f} max={s['max']:.3f}"
                  f"  median_ms={t['mean']:.2f}")
    print("wrote", out_path)


if __name__ == "__main__":
    main()
