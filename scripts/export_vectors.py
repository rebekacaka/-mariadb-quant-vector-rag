"""Write the committed snapshot of passage vectors from the loaded database (run once, output committed).

Every result in this project was measured on the vectors that ``make setup`` computed into our
database. This script copies exactly those vectors, as MariaDB stores them, into
``data_quant/chunk_vectors.f32.gz`` with its manifest ``data_quant/chunk_vectors.json``
(format: ``quantrag.vector_file``), so that ``make setup-sql`` can load the same corpus without
PyTorch or the model.

It chunks ``data_quant/pages.jsonl`` the way ``quantrag.ingest`` does and fetches, for every
passage, the row with the same article title and position. It stops without writing anything if a
passage is missing from the database or its stored text differs from the chunking: then the
database was loaded from other text or with other chunking, and its vectors would belong to other
passages.

Reads the ``articles`` and ``chunks`` tables and ``data_quant/pages.jsonl``; writes the two
snapshot files. Run it again only after a full reload of the corpus.

Usage: .venv/bin/python -m scripts.export_vectors
"""

import sys
from typing import Dict, List, Tuple

from quantrag.db import connect
from quantrag.ingest import read_articles
from quantrag.vector_file import MANIFEST_FILE, VECTORS_FILE, write_snapshot

STORED_SQL = """
SELECT a.title, c.chunk_index, c.chunk_text, c.embedding
FROM chunks c
JOIN articles a ON a.article_id = c.article_id
"""


def main() -> None:
    conn = connect()
    with conn.cursor() as cursor:
        cursor.execute(STORED_SQL)
        stored: Dict[Tuple[str, int], Tuple[str, bytes]] = {
            (title, index): (text, vector) for title, index, text, vector in cursor.fetchall()}
    conn.close()

    vectors: List[bytes] = []
    texts: List[str] = []
    for title, chunks in read_articles():
        for index, chunk in enumerate(chunks):
            row = stored.get((title, index))
            if row is None:
                sys.exit(f"passage {index} of {title!r} is not in the database")
            if row[0] != chunk["text"]:
                sys.exit(f"passage {index} of {title!r} differs from the chunking of pages.jsonl")
            texts.append(chunk["text"])
            vectors.append(row[1])
    if len(vectors) != len(stored):
        sys.exit(f"the database holds {len(stored)} passages, the chunking gives {len(vectors)}")

    write_snapshot(vectors, texts)
    print(f"wrote {len(vectors)} vectors to {VECTORS_FILE} and {MANIFEST_FILE}")


if __name__ == "__main__":
    main()
