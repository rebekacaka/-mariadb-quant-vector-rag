"""Download which corpus articles link to which, as a committed snapshot (``data_quant/links.jsonl``).

For each of the 204 titles in ``data_quant/corpus_titles.txt`` it asks the Wikipedia API for the
pages that article links to (``quantrag.fetch.fetch_links``: main namespace, redirects resolved),
pausing ``PAUSE_S`` seconds between titles so the API is not flooded, and writes one line per
article: ``{"from": title, "to": [titles]}``. All targets are kept, also those outside the corpus;
``quantrag.links`` keeps only edges between corpus articles when it loads them.

The links are fetched on a different date from the article text (``pages.jsonl``), so a link may
point to text that has changed since; only the set of edges is used, so we accept that. Like the
text, the file is committed, so setup never downloads it and results do not change with Wikipedia.

Usage (from the repository root): .venv/bin/python -m scripts.build_links
"""

import json
import time

from quantrag.corpus import load_titles
from quantrag.fetch import fetch_links

TITLES_FILE = "data_quant/corpus_titles.txt"
OUT_FILE = "data_quant/links.jsonl"
PAUSE_S = 0.2


def main() -> None:
    titles = load_titles(TITLES_FILE)
    with open(OUT_FILE, "w", encoding="utf-8") as out:
        for number, title in enumerate(titles, start=1):
            targets = fetch_links(title)
            out.write(json.dumps({"from": title, "to": targets}, ensure_ascii=False) + "\n")
            print(f"{number}/{len(titles)} {title}: {len(targets)} links")
            time.sleep(PAUSE_S)
    print("wrote", OUT_FILE)


if __name__ == "__main__":
    main()
