"""Load the committed corpus into MariaDB: articles, their passages and the passages' vectors.

For every article in ``data_quant/pages.jsonl`` that is not yet in the ``articles`` table:

1. insert the article: title, theme from ``corpus_titles.txt``, and its Wikipedia URL;
2. cut it into chunks of at most ``MAX_WORDS`` = 200 words (``quantrag.chunking``);
3. get its chunks' vectors: by default, embed them in one batch (``quantrag.embedding``); with
   ``--vectors``, take them from the committed snapshot (``quantrag.vector_file``) instead;
4. insert the chunks. An embedded vector is converted with ``VEC_FromText(%s)`` into MariaDB's
   VECTOR type; a snapshot vector already is MariaDB's binary VECTOR value and is bound as it is.
   MariaDB updates the vector index on ``chunks.embedding`` as the rows arrive;
5. commit.

After the last article it runs ``ANALYZE TABLE articles, chunks``. Without it the optimizer plans
the tutorial's joins from statistics taken while ``chunks`` held a few rows: it reads ``articles``
first and computes every distance (an exact search) instead of walking the vector index, and in
``make plan-stats`` waiting 30 s did not change that, while ``ANALYZE TABLE`` did (all builds). We
chose to analyze at the end of the load over leaving it to InnoDB's background recalculation
because a reader's plans then match the tutorial's, at the cost of one more statement per load.

One article is one transaction. If anything fails, ``rollback()`` removes the half-written
article and the script stops with the error. Articles committed earlier stay, and titles already
in the table are skipped, so running the script again continues where it stopped. This is what
keeping vectors in the transactional database buys: there is never an article without its
vectors, nor vectors without their article.

Embedding needs PyTorch and the model; a full load takes several minutes on a laptop CPU, almost
all of it spent embedding, and also counts chunks longer than the model's 512-token window (their
tail is not embedded). With ``--vectors`` neither is needed, so the module imports the model code
only when it embeds: ``make setup-sql`` loads the corpus with PyMySQL alone. Before inserting
anything it chunks every article and checks that the snapshot was written for exactly these
passages, so a snapshot can never be attached to the wrong text.

Usage: .venv/bin/python -m quantrag.ingest [--vectors]   (normally run for you by ``make setup``
       or, with --vectors, ``make setup-sql``)
"""

import argparse
import json
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Sequence, Tuple
from urllib.parse import quote

from pymysql.cursors import Cursor

from quantrag.chunking import chunk_article
from quantrag.corpus import load_categories
from quantrag.db import connect
from quantrag.vector_file import read_snapshot

if TYPE_CHECKING:                       # for the annotation only; imported for real when embedding
    from sentence_transformers import SentenceTransformer

PAGES_FILE = "data_quant/pages.jsonl"
TITLES_FILE = "data_quant/corpus_titles.txt"
MAX_WORDS = 200
ANALYZE_SQL = "ANALYZE TABLE articles, chunks"


def article_url(title: str) -> str:
    return "https://en.wikipedia.org/wiki/" + quote(title.replace(" ", "_"))


INSERT_ARTICLE_SQL = "INSERT INTO articles (title, category, url) VALUES (%s, %s, %s)"
# an embedded vector arrives as text "[...]" and is converted by MariaDB
INSERT_CHUNKS_TEXT_SQL = ("INSERT INTO chunks (article_id, section, word_count, chunk_text, chunk_index, "
                          "embedding) VALUES (%s, %s, %s, %s, %s, VEC_FromText(%s))")
# a snapshot vector is already MariaDB's binary VECTOR(384) value: bound as it is, no rounding
INSERT_CHUNKS_BINARY_SQL = ("INSERT INTO chunks (article_id, section, word_count, chunk_text, "
                            "chunk_index, embedding) VALUES (%s, %s, %s, %s, %s, %s)")

# (title, chunks) per article of pages.jsonl, in file order
Article = Tuple[str, List[Dict[str, str]]]


def read_articles(path: str = PAGES_FILE) -> List[Article]:
    """Every article of pages.jsonl with its chunks, in file order."""
    result: List[Article] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            page = json.loads(line)
            result.append((page["title"], chunk_article(page["title"], page["text"], MAX_WORDS)))
    return result


def insert_article(cursor: Cursor, title: str, category: str, chunks: List[Dict[str, str]],
                   vectors: Sequence[Any], binary: bool) -> int:
    cursor.execute(INSERT_ARTICLE_SQL, (title, category, article_url(title)))
    article_id = cursor.lastrowid  # grab auto-increment id from the insert above
    rows = [(article_id, chunk["section"], len(chunk["text"].split()), chunk["text"], index, vector)
            for index, (chunk, vector) in enumerate(zip(chunks, vectors))]
    cursor.executemany(INSERT_CHUNKS_BINARY_SQL if binary else INSERT_CHUNKS_TEXT_SQL, rows)
    return len(rows)


def embedded(model: "SentenceTransformer", texts: List[str]) -> Tuple[List[str], int]:
    """The chunks' vectors as text for VEC_FromText, and how many chunks exceed the token window."""
    from quantrag.embedding import embed, to_vector_text
    vectors = [to_vector_text(v) for v in embed(model, texts)]
    assert model.max_seq_length is not None
    too_long = sum(1 for t in texts if len(model.tokenizer(t)["input_ids"]) > model.max_seq_length)
    return vectors, too_long


def main() -> None:
    parser = argparse.ArgumentParser(description="Load the corpus into MariaDB.")
    parser.add_argument("--vectors", action="store_true",
                        help="take the vectors from the committed snapshot instead of embedding")
    args = parser.parse_args()

    categories = load_categories(TITLES_FILE)
    articles = read_articles()
    stored: Optional[Dict[str, List[bytes]]] = None
    model: Optional["SentenceTransformer"] = None
    if args.vectors:
        # check the snapshot against every passage before inserting anything
        flat = read_snapshot([c["text"] for _title, chunks in articles for c in chunks])
        stored, start = {}, 0
        for title, chunks in articles:
            stored[title] = flat[start:start + len(chunks)]
            start += len(chunks)
    else:
        from quantrag.embedding import load_model
        model = load_model()

    conn = connect()
    total, truncated = 0, 0
    with conn.cursor() as cursor:
        cursor.execute("SELECT title FROM articles")
        done = {row[0] for row in cursor.fetchall()}
        for title, chunks in articles:
            if title in done:
                continue
            try:
                if stored is not None:
                    count = insert_article(cursor, title, categories[title], chunks,
                                           stored[title], binary=True)
                else:
                    assert model is not None
                    vectors, too_long = embedded(model, [c["text"] for c in chunks])
                    count = insert_article(cursor, title, categories[title], chunks,
                                           vectors, binary=False)
                    truncated += too_long
                conn.commit()    # save article + all its chunks together
            except Exception:
                conn.rollback()  # revert partial inserts if anything crashes mid-article
                raise
            total += count
            print(title, count)
        cursor.execute(ANALYZE_SQL)     # fresh statistics for the optimizer (see the docstring)
        cursor.fetchall()
    conn.close()
    print("chunks inserted:", total)
    if stored is None:
        print("chunks over the token limit:", truncated)


if __name__ == "__main__":
    main()
