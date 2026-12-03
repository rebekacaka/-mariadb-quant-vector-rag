"""Ask the corpus a question in plain words and print the closest passages.

How a search runs:

1. the question gets the BGE instruction prefix ``QUERY_PREFIX`` (the model was trained to expect
   it on queries, not on passages) and is embedded into 384 numbers;
2. ``SEARCH_SQL`` finds the k chunks with the smallest ``VEC_DISTANCE_COSINE`` to the question,
   inside a subquery, so MariaDB can answer it with the HNSW vector index;
3. only those k rows are then joined to ``articles`` to get their titles.

The order of steps 2 and 3 is the lesson of this file. Written as a plain
``chunks JOIN articles ... ORDER BY distance LIMIT k``, the same query makes the optimizer start
from ``articles`` and skip the vector index (put EXPLAIN in front of it and look at the ``key``
column). Taking the nearest chunks first keeps the index and still returns relational data in
one statement.

For each of the top 5 passages it prints the cosine distance (0 means the same direction;
smaller is closer), ``Title > Section``, and the first 200 characters of the passage.

Usage: .venv/bin/python -m quantrag.search "how much do traders expect a stock price to move"
       make search Q="what is value at risk"
"""

import sys
from typing import Any, Sequence, Tuple

from pymysql.cursors import Cursor
from sentence_transformers import SentenceTransformer

from quantrag.db import connect
from quantrag.embedding import embed, load_model, to_vector_text

#instruction the BGE model card suggests putting before search queries
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

# nner query uses the vector index; the join happens afterwards so MariaDB can use the HNSW index first
#before matching article titles, otherwise joining first would force a slow scan over all rows
SEARCH_SQL = """
SELECT a.title, n.section, n.distance, n.chunk_text
FROM (
    SELECT article_id, section, chunk_text,
           VEC_DISTANCE_COSINE(embedding, VEC_FromText(%s)) AS distance
    FROM chunks
    ORDER BY distance
    LIMIT %s
) AS n
JOIN articles a ON a.article_id = n.article_id
ORDER BY n.distance
"""


#embeds the user question with the BGE retrieval prefix and runs the nearest neighbor query
#returns the top k closest chunks along with their article title, section, and cosine distance
def search(cursor: Cursor, model: SentenceTransformer, question: str, k: int = 5) -> Sequence[Tuple[Any, ...]]:
    vector = embed(model, [QUERY_PREFIX + question])[0] #grab index 0 since embed takes a list and returns a 2D array
    cursor.execute(SEARCH_SQL, (to_vector_text(vector), k))
    return cursor.fetchall()


def main() -> None:
    question = " ".join(sys.argv[1:])
    if not question:
        print('usage: python -m quantrag.search "your question"')
        return
    model = load_model()
    conn = connect()
    with conn.cursor() as cursor:
        for title, section, distance, text in search(cursor, model, question):
            print(f"{distance:.3f}  {title} > {section}")
            print("      ", " ".join(text.split())[:200])
    conn.close()


if __name__ == "__main__":
    main()