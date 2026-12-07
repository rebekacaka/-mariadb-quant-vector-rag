"""The four headline experiments repeated on several fresh index builds.

Filtered search, hybrid search, the index against the exact scan and one passage per article were
each measured on one index build, and every build is a different HNSW graph (FINDINGS.md
section 4). This script rebuilds the tables ``BUILDS`` times in the scratch database
``quantrag_test`` and runs the four experiments' own modules against each build, unchanged: only
``MARIADB_DATABASE`` differs, so no statement is written twice. The real database is only read.

Writes ``results/headline_builds.csv`` (columns build, measure, value), one row per measure and
build, and deletes the modules' per-build files. Do not run it together with ``make test-db``,
which uses the same scratch database.

Usage: .venv/bin/python -m scripts.headline_builds   (or: make headline-builds)
"""

import csv
import os
import statistics
import subprocess
import sys
from typing import Dict, List

from quantrag.db import connect

BUILDS = 5
OUT_FILE = "results/headline_builds.csv"
# identifiers cannot be bound; every name here is fixed text
DROP_DB_SQL = "DROP DATABASE IF EXISTS quantrag_test"
COPY_SQL = [
    "CREATE DATABASE quantrag_test CHARACTER SET utf8mb4",
    "CREATE TABLE quantrag_test.articles LIKE quantrag.articles",
    "CREATE TABLE quantrag_test.chunks LIKE quantrag.chunks",
    "CREATE TABLE quantrag_test.article_links LIKE quantrag.article_links",
    "CREATE TABLE quantrag_test.questions LIKE quantrag.questions",
    "INSERT INTO quantrag_test.articles SELECT * FROM quantrag.articles",
    "INSERT INTO quantrag_test.chunks SELECT * FROM quantrag.chunks",
    "INSERT INTO quantrag_test.article_links SELECT * FROM quantrag.article_links",
    "INSERT INTO quantrag_test.questions SELECT * FROM quantrag.questions",
]
ANALYZE_SQL = ("ANALYZE TABLE quantrag_test.articles, quantrag_test.chunks, "
               "quantrag_test.article_links")
Row = Dict[str, str]


def read(path: str) -> List[Row]:
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def measures(evaluation: List[Row], atlas: List[Row], filters: List[Row],
             diversity: List[Row]) -> Dict[str, float]:
    """The headline numbers of one build, from the four modules' result rows."""
    verdicts: Dict[str, Dict[str, str]] = {}
    for row in atlas:
        verdicts.setdefault(row["method"], {})[row["question_id"]] = row["verdict"]
    vector, hybrid = verdicts["vector"], verdicts["hybrid"]
    out: Dict[str, float] = {
        "index_recall10": statistics.mean(float(r["recall"]) for r in evaluation),
        "index_median_ms": statistics.median(float(r["index_ms"]) for r in evaluation),
        "exact_median_ms": statistics.median(float(r["exact_ms"]) for r in evaluation),
        "hybrid_fixed": sum(hybrid[q] == "found" and vector[q] != "found" for q in vector),
        "hybrid_broke": sum(hybrid[q] != "found" and vector[q] == "found" for q in vector),
    }
    index = [float(r["recall"]) for r in filters if r["strategy"] == "index"]
    over = [float(r["recall"]) for r in filters if r["strategy"] == "oversample"]
    out["filtered_index_worst_recall5"] = min(index)
    out["filtered_oversample_worst_recall5"] = min(over)
    for method in ("plain", "diverse"):
        rows = [r for r in diversity if r["method"] == method and r["run"] == "1"]
        out[f"{method}_found"] = sum(r["verdict"] == "found" for r in rows)
    return out


def main() -> None:
    # an optional run name keeps `make reproduce-all` from overwriting the committed file
    out_file = f"results/headline_builds_{sys.argv[1]}.csv" if len(sys.argv) > 1 else OUT_FILE
    conn = connect()
    results: List[Dict[str, object]] = []
    environment = {**os.environ, "MARIADB_DATABASE": "quantrag_test"}
    try:
        for build in range(1, BUILDS + 1):
            with conn.cursor() as cursor:
                for sql in [DROP_DB_SQL] + COPY_SQL:
                    cursor.execute(sql)
                conn.commit()
                cursor.execute(ANALYZE_SQL)
                cursor.fetchall()
            name = f"hb{build}"
            for module in ("evaluate", "atlas", "filters", "diversity"):
                subprocess.run([sys.executable, "-m", f"quantrag.{module}", name],
                               env=environment, check=True, stdout=subprocess.DEVNULL)
            files = [f"results/{name}.csv", f"results/atlas_{name}.csv",
                     f"results/filters_{name}.csv", f"results/diversity_{name}.csv"]
            found = measures(*(read(path) for path in files))
            for path in files + [f"results/filters_plans_{name}.csv"]:
                os.remove(path)
            for measure, value in found.items():
                results.append({"build": build, "measure": measure, "value": round(value, 4)})
            print("build", build, found, flush=True)
    finally:
        with conn.cursor() as cursor:
            cursor.execute(DROP_DB_SQL)
        conn.close()
    with open(out_file, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["build", "measure", "value"])
        writer.writeheader()
        writer.writerows(results)
    print("wrote", out_file)


if __name__ == "__main__":
    main()
