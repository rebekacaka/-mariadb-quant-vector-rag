"""Experiment E-4: does showing one passage per article (``--mode diverse``) find more answers?

The worry behind the diverse mode (doc 05 §5): long articles have many chunks, so the 5 nearest
passages can all come from one or two articles and push the correct article out of the list. The
diverse mode keeps only each article's best passage among the 50 nearest (``queries.DIVERSE_SQL``),
so its top 5 always names 5 articles.

For each of the 60 questions this script takes both lists through the vector index:

- plain: the 5 nearest chunks (``queries.VECTOR_SQL``), and how many distinct articles they name;
- diverse: 5 articles, one passage each (``queries.DIVERSE_SQL``, 50 candidates, fixed in advance).

Each list becomes a list of article ids, and ``metrics.verdict`` labels the question ``found``,
``confused`` (the rival article ranks ahead) or ``missed``. A question is *fixed* if plain did not
find the correct article and diverse did, *broken* the other way round; ``metrics.sign_test``
gives the two-sided p-value of fixed vs broken. ``RUNS`` runs; the search through one index build
is deterministic, so the runs should be identical, and the summary says whether they are.

Writes ``results/diversity.csv`` (columns run, question_id, category, method, distinct_articles,
correct_pos, rival_pos, verdict), or ``results/diversity_<run>.csv`` with a run name, and prints
per run: hit@5 and verdict counts of both methods, the distribution of distinct articles in the
plain top 5, fixed, broken and the sign-test p-value.

Usage: .venv/bin/python -m quantrag.diversity [run_name]   (or: make diversity)
"""

import csv
import os
import sys
from collections import Counter
from typing import Any, Dict, List

from pymysql.cursors import Cursor

from quantrag.db import connect
from quantrag.embedding import embed, load_model, to_vector_text
from quantrag.metrics import first_position, sign_test, verdict
from quantrag.queries import DIVERSE_SQL, VECTOR_SQL, diverse_params, vector_params
from quantrag.runs import results_path
from quantrag.search import QUERY_PREFIX

RUNS = 2
TOP = 5
QUESTIONS_SQL = ("SELECT question_id, question_text, category, correct_article_id, "
                 "rival_article_id FROM questions ORDER BY question_id")
CHUNK_ARTICLE_SQL = "SELECT chunk_id, article_id FROM chunks"


def article_list(cursor: Cursor, sql: str, params: Any, article_of: Dict[int, int]) -> List[int]:
    """Run a search statement (chunk_id in column 4) and return the article id of each row."""
    cursor.execute(sql, params)
    return [article_of[row[4]] for row in cursor.fetchall()]


def main() -> None:
    out_path = results_path("diversity", sys.argv[1] if len(sys.argv) > 1 else None)
    model = load_model()
    conn = connect()
    cursor = conn.cursor()

    cursor.execute(QUESTIONS_SQL)
    questions = cursor.fetchall()
    cursor.execute(CHUNK_ARTICLE_SQL)
    article_of: Dict[int, int] = {int(c): int(a) for c, a in cursor.fetchall()}
    vectors: List[bytes] = []
    for values in embed(model, [QUERY_PREFIX + q[1] for q in questions]):
        cursor.execute("SELECT VEC_FromText(%s)", (to_vector_text(values),))
        row = cursor.fetchone()
        assert row is not None
        vectors.append(row[0])                       # convert once, bind the binary VECTOR

    results: List[Dict[str, Any]] = []
    for run in range(1, RUNS + 1):
        for (qid, _text, category, correct_id, rival_id), vector in zip(questions, vectors):
            lists = {
                "plain": article_list(cursor, VECTOR_SQL, vector_params(vector, TOP), article_of),
                "diverse": article_list(cursor, DIVERSE_SQL, diverse_params(vector, TOP), article_of),
            }
            for method, articles in lists.items():
                correct_pos = first_position(articles, correct_id)
                rival_pos = first_position(articles, rival_id)
                results.append({
                    "run": run, "question_id": qid, "category": category, "method": method,
                    "distinct_articles": len(set(articles)),
                    "correct_pos": correct_pos, "rival_pos": rival_pos,
                    "verdict": verdict(correct_pos, rival_pos, TOP),
                })
    cursor.close()
    conn.close()

    os.makedirs("results", exist_ok=True)
    with open(out_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)

    per_run: List[List[Any]] = []
    for run in range(1, RUNS + 1):
        rows = [r for r in results if r["run"] == run]
        plain = {r["question_id"]: r for r in rows if r["method"] == "plain"}
        diverse = {r["question_id"]: r for r in rows if r["method"] == "diverse"}
        fixed = sum(1 for q in plain if plain[q]["verdict"] != "found" and diverse[q]["verdict"] == "found")
        broke = sum(1 for q in plain if plain[q]["verdict"] == "found" and diverse[q]["verdict"] != "found")
        distinct = Counter(r["distinct_articles"] for r in plain.values())
        print(f"run {run}:")
        for method, group in (("plain", plain), ("diverse", diverse)):
            verdicts = Counter(r["verdict"] for r in group.values())
            hit = sum(1 for r in group.values() if r["correct_pos"] is not None) / len(group)
            print(f"  {method:7} hit@{TOP}={hit:.3f} verdicts={dict(sorted(verdicts.items()))}")
        print(f"  distinct articles in plain top {TOP}: {dict(sorted(distinct.items()))}")
        print(f"  fixed={fixed} broke={broke} sign test p={sign_test(fixed, broke):.3f}")
        per_run.append([(r["question_id"], r["method"], r["verdict"], r["correct_pos"]) for r in rows])
    print("runs identical:", all(p == per_run[0] for p in per_run))
    print("wrote", out_path)


if __name__ == "__main__":
    main()
