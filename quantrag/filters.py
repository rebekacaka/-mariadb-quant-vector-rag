"""Experiment E-3: what a filter costs a vector search in MariaDB, in recall and in time.

A filtered vector search asks for the k nearest passages among those that pass an ordinary SQL
condition (an article theme, a minimum passage length). MariaDB can answer it in three ways, all
single statements in ``quantrag.queries``:

- ``exact``: scan every admitted chunk with the vector index switched off (``IGNORE INDEX``).
  Exact by construction, so its top 5 is the ground truth here.
- ``index``: the same statement with the optimizer free to choose. MariaDB 11.8 reads the HNSW
  index in distance order and drops the rows the filter rejects (``Using where``).
- ``oversample``: take the N = 5 x f nearest chunks through the index (f = 4, 10, 20), then
  filter. A selective filter can leave fewer than 5 rows.

Variants: ``index`` and ``oversample`` are also run with ``mhnsw_ef_search`` raised (to 100 for
index, to N for oversample), because the index keeps only ef_search candidates per search and a
LIMIT larger than that may not be served as asked.

Filters: each of the six themes (``a.category = ?``), ``c.word_count >= 40, 80, 150, 200``, and
"linked from" three articles (``EXISTS`` on ``article_links``): *Market microstructure*, *Implied
volatility* and *Value at risk*, chosen before the run for their spread of selectivity (3% to 17%
of chunks). The selectivity of a filter is the share of all chunks it admits (``ADMITTED_SQL``).

Method, per run, per filter, per strategy: one untimed warm-up pass over the 60 questions, then a
timed pass. Metrics over the 60 questions: recall@5 against the exact top 5 of the same run
(``quantrag.metrics.overlap_recall``; a short result counts as missing rows), the share of queries
that returned fewer than 5 rows, and the median query time. Two runs (``RUNS``), server warm.
Question vectors are converted to MariaDB's binary format once, before any timing.

Writes ``results/filters.csv`` (columns run, filter, selectivity, strategy, oversample, ef_search,
recall, short_results, median_ms), and ``results/filters_plans.csv`` with the ``EXPLAIN`` of each
statement shape for the most selective category, length and link filter. With a run name, both files get the
suffix ``_<run>``. Prints each row as it is measured.

Usage: .venv/bin/python -m quantrag.filters [run_name]   (or: make filters)
"""

import csv
import os
import statistics
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

from pymysql.cursors import Cursor

from quantrag.db import connect
from quantrag.embedding import embed, load_model, to_vector_text
from quantrag.metrics import overlap_recall
from quantrag.queries import (ADMITTED_SQL, CATEGORIES_SQL, FILTERED_EXACT_SQL,
                              FILTERED_INDEX_SQL, FILTERED_OVERSAMPLE_SQL, filter_params,
                              filtered_params, oversample_params, plan_rows, uses_vector_index)
from quantrag.runs import results_path
from quantrag.search import QUERY_PREFIX

K = 5
RUNS = 2
OVERSAMPLE_FACTORS = [4, 10, 20]
MIN_WORDS = [40, 80, 150, 200]
LINKED_FROM = ["Market microstructure", "Implied volatility", "Value at risk"]
INDEX_EF_RAISED = 100

SET_EF_SQL = "SET SESSION mhnsw_ef_search = %s"
GET_EF_SQL = "SELECT @@SESSION.mhnsw_ef_search"
TOTAL_SQL = "SELECT COUNT(*) FROM chunks"

# a filter is (name, category, min_words, linked_from); exactly one of the three is set
Filter = Tuple[str, Optional[str], Optional[int], Optional[str]]
# a strategy is (name, statement, oversample factor or 0, ef_search to set or None for the default)
Strategy = Tuple[str, str, int, Optional[int]]


def strategies(default_ef: int) -> List[Strategy]:
    result: List[Strategy] = [("exact", FILTERED_EXACT_SQL, 0, None),
                              ("index", FILTERED_INDEX_SQL, 0, None),
                              ("index", FILTERED_INDEX_SQL, 0, INDEX_EF_RAISED)]
    for factor in OVERSAMPLE_FACTORS:
        result.append(("oversample", FILTERED_OVERSAMPLE_SQL, factor, None))
        if K * factor > default_ef:
            # we chose to raise ef only where N exceeds the default, because at N <= ef the run
            # would repeat the plain oversample row, at the cost of an uneven grid in the table
            result.append(("oversample", FILTERED_OVERSAMPLE_SQL, factor, K * factor))
    return result


def params_for(strategy: Strategy, vector: bytes, flt: Filter) -> Tuple[Any, ...]:
    name, _sql, factor, _ef = strategy
    _fname, category, min_words, linked_from = flt
    if name == "oversample":
        return oversample_params(vector, K * factor, category, min_words, K, linked_from)
    return filtered_params(vector, category, min_words, K, linked_from)


def run_pass(cursor: Cursor, sql: str, params: Sequence[Tuple[Any, ...]]) -> Tuple[List[List[int]], List[float]]:
    """Run ``sql`` once per parameter tuple; return the chunk ids and the time of each query."""
    ids: List[List[int]] = []
    times: List[float] = []
    for p in params:
        start = time.perf_counter()
        cursor.execute(sql, p)
        rows = cursor.fetchall()
        times.append((time.perf_counter() - start) * 1000)
        ids.append([row[4] for row in rows])   # chunk_id is the fifth column of every statement
    return ids, times


def set_ef(cursor: Cursor, ef: Optional[int], default_ef: int) -> int:
    value = default_ef if ef is None else ef
    cursor.execute(SET_EF_SQL, (value,))
    return value


def record_plans(cursor: Cursor, vector: bytes, filters: List[Filter], default_ef: int) -> List[Dict[str, Any]]:
    """EXPLAIN every statement shape for the most selective category, length and link filters."""
    # filters are sorted most selective first
    chosen = [[f for f in filters if f[i] is not None][0] for i in (1, 2, 3)]
    out: List[Dict[str, Any]] = []
    for flt in chosen:
        for strategy in strategies(default_ef):
            name, sql, factor, ef = strategy
            used_ef = set_ef(cursor, ef, default_ef)
            # fixed keyword in front of a fixed statement; values stay bound parameters
            cursor.execute("EXPLAIN " + sql, params_for(strategy, vector, flt))
            columns = [d[0] for d in cursor.description or []]
            plan = plan_rows(columns, cursor.fetchall())
            for row in plan:
                out.append({"filter": flt[0], "strategy": name, "oversample": factor,
                            "ef_search": used_ef, "table": row.get("table"),
                            "type": row.get("type"), "key": row.get("key"),
                            "rows": row.get("rows"), "extra": row.get("Extra") or "",
                            "vector_index_used": uses_vector_index(plan)})
    set_ef(cursor, None, default_ef)
    return out


def main() -> None:
    run_name = sys.argv[1] if len(sys.argv) > 1 else None
    out_path = results_path("filters", run_name)
    plans_path = results_path("filters_plans", run_name)

    model = load_model()
    conn = connect()
    cursor = conn.cursor()

    cursor.execute("SELECT question_text FROM questions ORDER BY question_id")
    texts = [QUERY_PREFIX + row[0] for row in cursor.fetchall()]
    vectors: List[bytes] = []
    for values in embed(model, texts):
        cursor.execute("SELECT VEC_FromText(%s)", (to_vector_text(values),))
        row = cursor.fetchone()
        assert row is not None
        vectors.append(row[0])   # convert once, to a binary VECTOR

    cursor.execute(GET_EF_SQL)
    ef_row = cursor.fetchone()
    assert ef_row is not None
    default_ef = int(ef_row[0])

    cursor.execute(CATEGORIES_SQL)
    filters: List[Filter] = [(f"category={c}", c, None, None) for (c,) in cursor.fetchall()]
    filters += [(f"min_words={n}", None, n, None) for n in MIN_WORDS]
    filters += [(f"linked_from={t}", None, None, t) for t in LINKED_FROM]

    cursor.execute(TOTAL_SQL)
    total_row = cursor.fetchone()
    assert total_row is not None
    total = int(total_row[0])
    selectivity: Dict[str, float] = {}
    for name, category, min_words, linked_from in filters:
        cursor.execute(ADMITTED_SQL, filter_params(category, min_words, linked_from))
        admitted_row = cursor.fetchone()
        assert admitted_row is not None
        selectivity[name] = int(admitted_row[0]) / total
    # most selective first, so the plans file shows the hardest case of each kind
    filters.sort(key=lambda f: selectivity[f[0]])

    results: List[Dict[str, Any]] = []
    for run in range(1, RUNS + 1):
        for flt in filters:
            set_ef(cursor, None, default_ef)
            exact_params = [filtered_params(v, flt[1], flt[2], K, flt[3]) for v in vectors]
            truth, _ = run_pass(cursor, FILTERED_EXACT_SQL, exact_params)
            for strategy in strategies(default_ef):
                name, sql, factor, ef = strategy
                used_ef = set_ef(cursor, ef, default_ef)
                params = [params_for(strategy, v, flt) for v in vectors]
                run_pass(cursor, sql, params)                     # warm-up, not timed
                found, times = run_pass(cursor, sql, params)
                row = {
                    "run": run,
                    "filter": flt[0],
                    "selectivity": round(selectivity[flt[0]], 4),
                    "strategy": name,
                    "oversample": factor,
                    "ef_search": used_ef,
                    "recall": round(statistics.mean(
                        overlap_recall(f, t) for f, t in zip(found, truth)), 4),
                    "short_results": round(statistics.mean(
                        1.0 if len(f) < K else 0.0 for f in found), 4),
                    "median_ms": round(statistics.median(times), 3),
                }
                results.append(row)
                print(row)
    set_ef(cursor, None, default_ef)

    plans = record_plans(cursor, vectors[0], filters, default_ef)
    cursor.close()
    conn.close()

    os.makedirs("results", exist_ok=True)
    with open(out_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)
    with open(plans_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(plans[0].keys()))
        writer.writeheader()
        writer.writerows(plans)
    print("wrote", out_path, "and", plans_path)


if __name__ == "__main__":
    main()
