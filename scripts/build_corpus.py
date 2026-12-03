"""Download every article in the title list and save the corpus as one JSON Lines file.

Reads ``data_quant/corpus_titles.txt``, fetches each article's plain text with
``quantrag.fetch.fetch_article_text`` (one request per article, 0.2 s apart so the Wikipedia API
is not flooded) and writes one line per article to ``data_quant/pages.jsonl``::

    {"title": "Value at risk", "text": "Value at risk (VaR) is a measure of the risk of ..."}

An article that fails to download is printed as ``skipped`` and the run continues.

You do not need to run this. Its output is committed, so every reader works on the same text even
after the articles are edited on Wikipedia. Running it again overwrites ``pages.jsonl`` with
today's versions, which changes the chunks and every measured result.

Usage (from the repository root, so that ``quantrag`` can be imported):
    .venv/bin/python -m scripts.build_corpus
"""

import json
import time

from quantrag.corpus import load_titles
from quantrag.fetch import fetch_article_text

TITLES_FILE = "data_quant/corpus_titles.txt"
OUT_FILE = "data_quant/pages.jsonl"


def main() -> None:
    titles = load_titles(TITLES_FILE)
    with open(OUT_FILE, "w", encoding="utf-8") as out:
        for i, title in enumerate(titles, start=1):
            try:
                text = fetch_article_text(title)
            except Exception as err:
                print("skipped", title, err)
                continue
            record = {"title": title, "text": text}
            out.write(json.dumps(record, ensure_ascii=False) + "\n")
            print(i, "of", len(titles), title, len(text))
            time.sleep(0.2)


if __name__ == "__main__":
    main()