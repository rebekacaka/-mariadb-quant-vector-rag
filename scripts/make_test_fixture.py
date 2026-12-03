"""Write the small test corpus used by the database integration tests (``tests/test_db.py``).

The integration tests need real passages with real vectors: synthetic random vectors would not
show how the index behaves on embeddings. This script copies the first ``CHUNKS_PER_ARTICLE``
passages of three articles from three themes, with their stored embeddings as text
(``VEC_ToText``), from the loaded ``quantrag`` database into ``tests/fixtures/mini_corpus.json``.
No embedding model is needed to load it, so CI needs only a MariaDB server.

We chose a JSON data file over a ``.sql`` file of INSERT statements, because the test harness then
loads it with bound ``%s`` parameters like every other statement in the project, at the cost of not
being loadable with the ``mariadb`` client alone. Article ids are renumbered 1-3 so the tests do not
depend on ids in the real database.

Reads: the ``articles`` and ``chunks`` tables. Writes: ``tests/fixtures/mini_corpus.json``.
Run it again only if the corpus changes; the committed file is what the tests use.

Usage: .venv/bin/python -m scripts.make_test_fixture
"""

import json
from typing import Any, Dict, List

from quantrag.db import connect

OUT_PATH = "tests/fixtures/mini_corpus.json"
TITLES = ["Implied volatility", "Value at risk", "Yield curve"]     # derivatives, risk, macro
CHUNKS_PER_ARTICLE = 10

ARTICLE_SQL = "SELECT title, category, url FROM articles WHERE title = %s"
CHUNKS_SQL = """
SELECT c.section, c.word_count, c.chunk_text, c.chunk_index, VEC_ToText(c.embedding)
FROM chunks c JOIN articles a ON a.article_id = c.article_id
WHERE a.title = %s
ORDER BY c.chunk_index
LIMIT %s
"""


def main() -> None:
    conn = connect()
    articles: List[Dict[str, Any]] = []
    chunks: List[Dict[str, Any]] = []
    with conn.cursor() as cursor:
        for article_id, title in enumerate(TITLES, start=1):
            cursor.execute(ARTICLE_SQL, (title,))
            row = cursor.fetchone()
            assert row is not None, f"article {title!r} is not loaded"
            articles.append({"article_id": article_id, "title": row[0], "category": row[1],
                             "url": row[2]})
            cursor.execute(CHUNKS_SQL, (title, CHUNKS_PER_ARTICLE))
            for section, words, text, index, vector in cursor.fetchall():
                chunks.append({"article_id": article_id, "section": section,
                               "word_count": int(words), "chunk_text": text,
                               "chunk_index": int(index), "embedding": vector})
    conn.close()
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump({"source": "scripts/make_test_fixture.py", "articles": articles,
                   "chunks": chunks}, f, ensure_ascii=False, indent=1)
        f.write("\n")
    print("wrote", OUT_PATH, len(articles), "articles", len(chunks), "chunks")


if __name__ == "__main__":
    main()
