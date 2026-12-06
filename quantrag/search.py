"""Ask the corpus a question in plain words and print the closest passages.

How a search runs:

1. the question gets the BGE instruction prefix ``QUERY_PREFIX`` (the model was trained to expect
   it on queries, not on passages) and is embedded into 384 numbers;
2. the numbers are converted once into MariaDB's binary ``VECTOR`` with ``VEC_FromText`` and bound
   as a parameter, so the conversion is not repeated for each row;
3. one statement from ``quantrag.queries`` finds the passages, chosen by the flags:

   - ``--mode vector`` (default): the k nearest chunks, taken in a derived table through the HNSW
     vector index, then joined to ``articles`` for the titles;
   - ``--category``, ``--min-words`` and ``--linked-from`` restrict the search with ordinary SQL predicates in the
     same statement. ``--strategy`` says how: ``index`` (the optimizer reads the vector index in
     distance order and drops rows the filter rejects, until k rows pass), ``exact`` (scan every
     admitted row, index off) or ``oversample`` (k x 20 nearest through the index, then filter;
     shown for comparison, it can return fewer than k rows). ``auto`` (default) is ``index``:
     in ``make filters`` it kept recall@5 at 1.0 for every one of 13 filters;
   - ``--mode hybrid``: vector and ``FULLTEXT`` keyword rankings fused by reciprocal rank fusion;
   - ``--mode diverse``: like ``vector``, but at most one passage per article (the best one among
     the 50 nearest), so one long article cannot fill the whole list.

``--embedder`` chooses how the question is embedded: sentence-transformers (``make setup``) or the
same model's ONNX export (``quantrag.onnx_embedding``), which needs no PyTorch and so works after
``make setup-sql`` (``make search-light``). ``make onnx-check`` measured that both give the same
vectors and the same passages.

``--explain`` prints the query plan of the statement that actually ran and says whether MariaDB
used the vector index (``key = embedding``). This is how to see the feature at work.

For each passage it prints the score (cosine distance: 0 means the same direction, smaller is
closer; for hybrid the fused RRF score, larger is better), ``Title > Section``, and the first 200
characters of the passage.

Exit codes: 0 found, 1 database unreachable, 2 usage error or unknown category.

Usage: .venv/bin/python -m quantrag.search "how much do traders expect a stock price to move"
       .venv/bin/python -m quantrag.search --linked-from "Value at risk" "how bad can losses get"
       .venv/bin/python -m quantrag.search --category risk --explain "what is value at risk"
       make search Q="what is value at risk" ARGS="--min-words 80 --strategy exact"
       make search-light Q="what is value at risk"     (no PyTorch: --embedder onnx)
"""

import importlib.util
import sys
from typing import Any, Dict, List, Sequence, Tuple

import pymysql
from pymysql.cursors import Cursor

from quantrag.db import connect
from quantrag.embedding import to_vector_text
from quantrag.queries import (CATEGORIES_SQL, DEFAULT_OVERSAMPLE, DIVERSE_SQL, FILTERED_EXACT_SQL,
                              FILTERED_INDEX_SQL, FILTERED_OVERSAMPLE_SQL, HYBRID_SEARCH_SQL,
                              TITLE_EXISTS_SQL, VECTOR_SQL, diverse_params, filtered_params, hybrid_params,
                              oversample_params, plan_rows, uses_vector_index, vector_params)
from quantrag.search_args import SearchArgs, choose_embedder, parse_args

# instruction the BGE model card suggests putting before search queries
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

Rows = Sequence[Tuple[Any, ...]]


def question_vector(embedder: str, question: str) -> List[float]:
    """The question's 384 numbers, with the query prefix, from the chosen embedder. Each library
    is imported only on its own path, so the onnx path never loads PyTorch."""
    text = QUERY_PREFIX + question
    if embedder == "onnx":
        from quantrag.onnx_embedding import embed_onnx, load_embedder
        return embed_onnx(load_embedder(), [text])[0]
    from quantrag.embedding import embed, load_model
    return [float(x) for x in embed(load_model(), [text])[0]]


def to_binary(cursor: Cursor, values: List[float]) -> bytes:
    """Convert the vector once to MariaDB's binary VECTOR format."""
    cursor.execute("SELECT VEC_FromText(%s)", (to_vector_text(values),))
    row = cursor.fetchone()
    assert row is not None
    return row[0]


def categories(cursor: Cursor) -> List[str]:
    cursor.execute(CATEGORIES_SQL)
    return [row[0] for row in cursor.fetchall()]


def choose_statement(args: SearchArgs, vector: bytes) -> Tuple[str, Tuple[Any, ...]]:
    """The statement and parameters for the flags; ``auto`` means ``index``."""
    if args.mode == "hybrid":
        return HYBRID_SEARCH_SQL, hybrid_params(vector, args.question, args.k)
    if args.mode == "diverse":
        return DIVERSE_SQL, diverse_params(vector, args.k)
    if not args.filtered:
        return VECTOR_SQL, vector_params(vector, args.k)
    if args.strategy == "exact":
        return FILTERED_EXACT_SQL, filtered_params(vector, args.category, args.min_words, args.k,
                                                   args.linked_from)
    if args.strategy in ("auto", "index"):
        # auto follows make filters (results/filters.csv): MariaDB's own index-then-filter plan kept recall
        # at 1.0 for every filter, while oversampling lost up to 85% of the true top 5
        return FILTERED_INDEX_SQL, filtered_params(vector, args.category, args.min_words, args.k,
                                                   args.linked_from)
    candidates = args.k * DEFAULT_OVERSAMPLE
    return FILTERED_OVERSAMPLE_SQL, oversample_params(vector, candidates, args.category,
                                                      args.min_words, args.k, args.linked_from)


def run_search(cursor: Cursor, args: SearchArgs, vector: bytes) -> Tuple[Rows, str, Tuple[Any, ...]]:
    """Run the search; return the rows and the statement that produced them."""
    sql, params = choose_statement(args, vector)
    cursor.execute(sql, params)
    rows = cursor.fetchall()
    if args.filtered and args.strategy == "oversample" and len(rows) < args.k:
        # we chose a warning over a silent fallback, because --strategy oversample exists to show
        # this failure mode; the default strategy does not have it
        print(f"note: only {len(rows)} of {args.k} passages passed the filter among the "
              f"{args.k * DEFAULT_OVERSAMPLE} nearest; --strategy index returns all {args.k}",
              file=sys.stderr)
    return rows, sql, params


def explain(cursor: Cursor, sql: str, params: Tuple[Any, ...]) -> List[Dict[str, Any]]:
    # the EXPLAIN keyword is fixed text in front of a fixed statement; values stay bound parameters
    cursor.execute("EXPLAIN " + sql, params)
    columns = [d[0] for d in cursor.description or []]
    return plan_rows(columns, cursor.fetchall())


def print_plan(plan: List[Dict[str, Any]]) -> None:
    print("query plan (EXPLAIN):")
    for row in plan:
        print(f"  table={row.get('table')} type={row.get('type')} key={row.get('key')} "
              f"rows={row.get('rows')} {row.get('Extra') or ''}".rstrip())
    used = "yes" if uses_vector_index(plan) else "no"
    print(f"vector index used: {used}")


def main() -> None:
    args = parse_args(sys.argv[1:])
    try:
        conn = connect()
    except KeyError as exc:
        # a setting missing from .env (and from the shell): name it instead of a traceback
        print(f"{exc.args[0]} is not set. Run `make db` (it creates .env from .env.example and adds "
              f"the application user's password), or set it in the shell.", file=sys.stderr)
        sys.exit(1)
    except (pymysql.err.OperationalError, FileNotFoundError) as exc:
        print(f"cannot reach MariaDB ({exc}). Start it with `make db` (and `make setup` the "
              f"first time).", file=sys.stderr)
        sys.exit(1)

    with conn.cursor() as cursor:
        if args.category is not None:
            known = categories(cursor)
            if args.category not in known:
                print(f"unknown category {args.category!r}; choose one of: {', '.join(known)}",
                      file=sys.stderr)
                conn.close()
                sys.exit(2)

        if args.linked_from is not None:
            cursor.execute(TITLE_EXISTS_SQL, (args.linked_from,))
            found = cursor.fetchone()
            if not found or found[0] == 0:
                print(f"no article titled {args.linked_from!r} in the corpus; use a title from "
                      f"data_quant/corpus_titles.txt, e.g. 'Value at risk'", file=sys.stderr)
                conn.close()
                sys.exit(2)

        installed = importlib.util.find_spec("sentence_transformers") is not None
        embedder = choose_embedder(args.embedder, installed)
        try:
            values = question_vector(embedder, args.question)
        except ImportError as exc:
            print(f"--embedder {embedder} needs a library that is not installed ({exc.name}). "
                  f"Use `make search` after `make setup`, or `make search-light`.", file=sys.stderr)
            conn.close()
            sys.exit(2)
        vector = to_binary(cursor, values)
        rows, sql, params = run_search(cursor, args, vector)

        for title, section, score, text, _chunk_id in rows:
            print(f"{score:.4f}  {title} > {section}" if args.mode == "hybrid"
                  else f"{score:.3f}  {title} > {section}")
            print("      ", " ".join(text.split())[:200])
        if not rows:
            print("no passages matched", file=sys.stderr)

        if args.explain:
            print_plan(explain(cursor, sql, params))
    conn.close()


if __name__ == "__main__":
    main()
