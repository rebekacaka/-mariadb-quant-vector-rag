"""QuantRAG: semantic search over quantitative-finance Wikipedia articles, inside MariaDB.

The package is a small pipeline. In the order the data flows through it:

    corpus.py          which articles are in the project (data_quant/corpus_titles.txt)
    fetch.py           download article text from the Wikipedia API (used once, output committed)
    chunking.py        clean the text and cut it into passages of at most 200 words
    embedding.py       turn text into 384-number vectors with BAAI/bge-small-en-v1.5
    db.py              connect to MariaDB using the settings in .env
    app_user.py        create the database user the code connects as (project rights only)
    ingest.py          store articles, passages and vectors, one transaction per article
    vector_file.py     the committed snapshot of passage vectors (load without the model)
    load_questions.py  store the 60 ground-truth questions
    search.py          ask a question, get the closest passages (the user-facing command)
    evaluate.py        recall and latency of the vector index against an exact scan
    atlas.py           which questions are found, confused or missed, vector vs hybrid
    sweep.py           recall and speed as the index search width (mhnsw_ef_search) grows
    metrics.py         the scoring rules used by atlas.py

Every module that has a main() is run as ``.venv/bin/python -m quantrag.<module>`` from the
repository root; the Makefile wraps the common ones (``make setup``, ``make search``).
"""
