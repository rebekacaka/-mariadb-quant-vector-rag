"""Download more real Wikipedia articles, used only to make the scale test's table larger.

The project's corpus (204 articles) and its results are not touched. ``quantrag.scale_real`` needs
more *real* passages than the corpus has. Candidates are the articles the 204 link to that are not
already in the corpus, ordered by how many corpus articles link to them (then by title), so the
extra text is close to the subject. The first ``ARTICLES`` of them are downloaded.

The chosen titles and the revision each text came from are written to
``data_quant/scale_titles.tsv`` (committed). If that file exists, its titles are downloaded again;
Wikipedia serves today's text, so an article edited since can differ from the recorded revision.
The text itself goes to ``data_quant/scale_pages.jsonl``. The copy the results were measured on is
committed compressed (``data_quant/scale_pages.jsonl.gz``), because Wikipedia only serves today's
text; ``make scale-real`` reads that copy, so this script is not needed to repeat the experiment.

Usage: .venv-sql/bin/python -m scripts.fetch_scale_corpus
"""

import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from typing import Any, Dict, List, Set, Tuple

TITLES_FILE = "data_quant/scale_titles.tsv"
PAGES_FILE = "data_quant/scale_pages.jsonl"
CORPUS_FILE = "data_quant/pages.jsonl"
ARTICLES = 900
PAUSE_S = 1.0
API = "https://en.wikipedia.org/w/api.php?"
# generic on purpose: the request names the program, not the person running it
USER_AGENT = "QuantRAG-scale-test/0.1 (student database project)"


def candidates(links: Dict[str, List[str]], corpus: Set[str], count: int) -> List[str]:
    """The ``count`` most linked-to titles outside the corpus; lists and namespaces left out."""
    score: Counter = Counter()
    for source in links:
        for target in set(links[source]):
            if target in corpus or target.startswith(("List of", "Index of", "Outline of")):
                continue
            score[target] += 1
    return [title for title, _ in sorted(score.items(), key=lambda kv: (-kv[1], kv[0]))[:count]]


def get(parameters: Dict[str, Any]) -> Dict[str, Any]:
    """One API request, retried with a growing pause when the server asks us to slow down."""
    url = API + urllib.parse.urlencode(parameters)
    for attempt in range(6):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            data = json.loads(urllib.request.urlopen(request, timeout=60).read())
            time.sleep(PAUSE_S)
            return data
        except (urllib.error.URLError, TimeoutError) as err:
            # a throttled request says how long to wait; otherwise wait longer each time
            headers = getattr(err, "headers", None)
            wait = int((headers.get("Retry-After") if headers else None) or 5 * 2 ** attempt)
            print("waiting", wait, "s after", err, flush=True)
            time.sleep(wait)
    raise RuntimeError("Wikipedia did not answer after 6 attempts")


def linked_titles(title: str) -> List[str]:
    parameters: Dict[str, Any] = {"action": "query", "generator": "links", "titles": title,
                                  "gplnamespace": 0, "gpllimit": "max", "redirects": 1,
                                  "format": "json", "formatversion": 2}
    found: List[str] = []
    while True:
        data = get(parameters)
        found += [p["title"] for p in data.get("query", {}).get("pages", []) if not p.get("missing")]
        if "continue" not in data:
            return found
        parameters.update(data["continue"])


def article(title: str) -> Tuple[str, int]:
    """(plain text, revision id) of an article as it is today."""
    data = get({"action": "query", "prop": "extracts|revisions", "explaintext": 1, "rvprop": "ids",
                "titles": title, "format": "json", "formatversion": 2})
    page = data["query"]["pages"][0]
    return page.get("extract", ""), int(page.get("revisions", [{}])[0].get("revid", 0))


def main() -> None:
    with open(CORPUS_FILE, encoding="utf-8") as f:
        corpus = [json.loads(line)["title"] for line in f]
    if os.path.exists(TITLES_FILE):
        with open(TITLES_FILE, encoding="utf-8") as f:
            titles = [line.split("\t")[0] for line in f.read().splitlines()[1:]]
    else:
        links: Dict[str, List[str]] = {}
        for i, title in enumerate(corpus, start=1):
            links[title] = linked_titles(title)
            print("links", i, "of", len(corpus), flush=True)
        titles = candidates(links, set(corpus), ARTICLES)
    # resumable: articles already in the output file are not requested again
    saved: Dict[str, int] = {}
    if os.path.exists(PAGES_FILE):
        with open(PAGES_FILE, encoding="utf-8") as f:
            for line in f:
                page = json.loads(line)
                saved[page["title"]] = int(page.get("revision", 0))
    with open(PAGES_FILE, "a", encoding="utf-8") as out:
        for i, title in enumerate(titles, start=1):
            if title in saved:
                continue
            text, revision = article(title)
            if text:
                record = {"title": title, "text": text, "revision": revision}
                out.write(json.dumps(record, ensure_ascii=False) + "\n")
                out.flush()
                saved[title] = revision
            print("article", i, "of", len(titles), flush=True)
    revisions = [(t, saved[t]) for t in titles if t in saved]
    with open(TITLES_FILE, "w", encoding="utf-8") as f:
        f.write("title\trevision\n" + "".join(f"{t}\t{r}\n" for t, r in revisions))
    print("wrote", len(revisions), "articles")


if __name__ == "__main__":
    main()
