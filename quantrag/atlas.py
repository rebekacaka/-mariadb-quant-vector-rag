import csv
import os
from collections import Counter
from typing import List

from pymysql.cursors import Cursor

from quantrag.db import connect
from quantrag.embedding import embed, load_model, to_vector_text
from quantrag.evaluate import INDEXED_SQL
from quantrag.metrics import first_position, verdict
from quantrag.search import QUERY_PREFIX

CANDIDATES = 50

# 1e0 forces floating point division in MariaDB so 1 / (60 + pos) does not become 0
# combines top 50 vector matches and top 50 fulltext keyword matches using reciprocal rank fusion
HYBRID_SQL = """
WITH vec AS (
  SELECT chunk_id, ROW_NUMBER() OVER (ORDER BY distance) AS pos
  FROM (SELECT chunk_id, VEC_DISTANCE_COSINE(embedding, %s) AS distance
        FROM chunks ORDER BY distance LIMIT 50) AS v
),
kw AS (
  SELECT chunk_id, ROW_NUMBER() OVER (ORDER BY score DESC, chunk_id) AS pos
  FROM (SELECT chunk_id, MATCH(chunk_text) AGAINST (%s) AS score
        FROM chunks WHERE MATCH(chunk_text) AGAINST (%s)
        ORDER BY score DESC, chunk_id LIMIT 50) AS k
),
fused AS (
  SELECT chunk_id, SUM(1e0 / (60 + pos)) AS rrf
  FROM (SELECT chunk_id, pos FROM vec
        UNION ALL
        SELECT chunk_id, pos FROM kw) AS both_lists
  GROUP BY chunk_id
)
SELECT c.article_id
FROM fused JOIN chunks c ON c.chunk_id = fused.chunk_id
ORDER BY fused.rrf DESC, fused.chunk_id
LIMIT 50
"""


def vector_articles(cursor: Cursor, vector: bytes, text: str) -> List[int]:
    cursor.execute(INDEXED_SQL, (vector, CANDIDATES))
    articles = []
    for row in cursor.fetchall():
        articles.append(row[1])
    return articles


def hybrid_articles(cursor: Cursor, vector: bytes, text: str) -> List[int]:
    cursor.execute(HYBRID_SQL, (vector, text, text))
    articles = []
    for row in cursor.fetchall():
        articles.append(row[0])
    return articles


def main() -> None:
    model = load_model()
    conn = connect()
    cursor = conn.cursor()

    cursor.execute("SELECT question_id, question_text, category, correct_article_id, "
                   "rival_article_id FROM questions ORDER BY question_id")
    questions = cursor.fetchall()

    prefixed = []
    for q in questions:
        prefixed.append(QUERY_PREFIX + q[1])
    raw = embed(model, prefixed)

    rows = []
    for (qid, text, category, correct_id, rival_id), values in zip(questions, raw):
        cursor.execute("SELECT VEC_FromText(%s)", (to_vector_text(values),))
        vec_row = cursor.fetchone()
        assert vec_row is not None
        vector = vec_row[0]

        for method, run in (("vector", vector_articles), ("hybrid", hybrid_articles)):
            articles = run(cursor, vector, text)
            correct_pos = first_position(articles, correct_id)
            rival_pos = first_position(articles, rival_id)
            rows.append({
                "question_id": qid,
                "category": category,
                "method": method,
                "correct_pos": correct_pos,
                "rival_pos": rival_pos,
                "verdict": verdict(correct_pos, rival_pos),
            })

    cursor.close()
    conn.close()

    os.makedirs("results", exist_ok=True)
    with open("results/atlas.csv", "w", encoding="utf-8", newline="") as f:
        fieldnames = ["question_id", "category", "method", "correct_pos", "rival_pos", "verdict"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    # compare vector vs hybrid verdicts per category to count how many questions improved or regressed
    base = {}
    hybrid = []
    for r in rows:
        if r["method"] == "vector":
            base[r["question_id"]] = r
        else:
            hybrid.append(r)

    categories = sorted({r["category"] for r in rows}) + ["ALL"]
    for category in categories:
        group = []
        for r in hybrid:
            if category == "ALL" or r["category"] == category:
                group.append(r)

        before = Counter()
        after = Counter()
        fixed = 0
        broke = 0

        for r in group:
            old_verdict = base[r["question_id"]]["verdict"]
            new_verdict = r["verdict"]
            before[old_verdict] += 1
            after[new_verdict] += 1

            if old_verdict != "found" and new_verdict == "found":
                fixed = fixed + 1
            if old_verdict == "found" and new_verdict != "found":
                broke = broke + 1

        print(category, "vector", dict(before), "| hybrid", dict(after),
              "| fixed", fixed, "broke", broke)


if __name__ == "__main__":
    main()