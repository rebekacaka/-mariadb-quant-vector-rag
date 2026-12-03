import json
from typing import Tuple
from urllib.parse import quote

from pymysql.cursors import Cursor
from sentence_transformers import SentenceTransformer

from quantrag.chunking import chunk_article
from quantrag.corpus import load_categories
from quantrag.db import connect
from quantrag.embedding import embed, load_model, to_vector_text

PAGES_FILE = "data_quant/pages.jsonl"
TITLES_FILE = "data_quant/corpus_titles.txt"
MAX_WORDS = 200


def article_url(title: str) -> str:
    return "https://en.wikipedia.org/wiki/" + quote(title.replace(" ", "_"))


def insert_article(cursor: Cursor, model: SentenceTransformer, title: str,
                   category: str, text: str) -> Tuple[int, int]:
    cursor.execute(
        "INSERT INTO articles (title, category, url) VALUES (%s, %s, %s)",
        (title, category, article_url(title)),
    )
    article_id = cursor.lastrowid  # grab auto-increment id from the insert above

    chunks = chunk_article(title, text, MAX_WORDS)
    texts = [chunk["text"] for chunk in chunks]
    vectors = embed(model, texts)

    rows = []
    for index, (chunk, vector) in enumerate(zip(chunks, vectors)):
        rows.append((article_id, chunk["section"], len(chunk["text"].split()),
                     chunk["text"], index, to_vector_text(vector)))
    cursor.executemany(
        "INSERT INTO chunks (article_id, section, word_count, chunk_text, chunk_index, embedding) "
        "VALUES (%s, %s, %s, %s, %s, VEC_FromText(%s))",  # convert "[...]" string into MariaDB VECTOR
        rows,
    )

    assert model.max_seq_length is not None
    too_long = sum(1 for t in texts
                   if len(model.tokenizer(t)["input_ids"]) > model.max_seq_length)
    return len(rows), too_long


def main() -> None:
    categories = load_categories(TITLES_FILE)
    model = load_model()
    conn = connect()
    total, truncated = 0, 0
    with conn.cursor() as cursor, open(PAGES_FILE, encoding="utf-8") as f:
        cursor.execute("SELECT title FROM articles")
        done = {row[0] for row in cursor.fetchall()}
        for line in f:
            page = json.loads(line)
            title = page["title"]
            if title in done:
                continue
            try:
                count, too_long = insert_article(
                    cursor, model, title, categories[title], page["text"])
                conn.commit()    # save article + all its chunks together
            except Exception:
                conn.rollback()  # revert partial inserts if anything crashes mid-article
                raise
            total += count
            truncated += too_long
            print(title, count)
    conn.close()
    print("chunks inserted:", total)
    print("chunks over the token limit:", truncated)


if __name__ == "__main__":
    main()