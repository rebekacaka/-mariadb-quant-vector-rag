"""Download article text from the Wikipedia (MediaWiki) API.

- ``fetch_article_text(title)`` asks ``https://en.wikipedia.org/w/api.php`` for the plain-text
  extract of one article (``action=query&prop=extracts&explaintext=1``) and returns it. The API
  gives a whole-article extract for only one page per request, so the corpus is downloaded with
  one request per title.
- ``fetch_links(title)`` returns the titles of the articles one article links to
  (``generator=links``, main namespace only, redirects resolved, following ``continue`` until the
  list is complete). Used by ``scripts/build_links.py``.
- ``fetch_summary(title)`` returns the short REST summary of an article as a dict. It was our
  first test of the API and the pipeline does not use it.

Every request sends ``quantrag.config.USER_AGENT``; without it Wikipedia answers HTTP 403.

This is the only module that uses the network, and only ``scripts/build_corpus.py`` and
``scripts/build_links.py`` call it. Their output is committed as ``data_quant/pages.jsonl`` and
``data_quant/links.jsonl``, so the normal setup never downloads
articles and the results do not change when Wikipedia is edited.

Usage (as a library):
    from quantrag.fetch import fetch_article_text
    text = fetch_article_text("Value at risk")
"""

import json
import urllib.request
import urllib.parse
from typing import Any, Dict, List, Set
#fetch_summary is the fetch stage of the ingestion layer
#by pulling data from the API, i am able to parse this python dictionary and INSERT it into MariaDb to store it and have local cupy of the data 
from quantrag.config import USER_AGENT


#url-> request built from url-> response (send the request) -> raw_nytes -> dictionary 
def fetch_summary(tittle: str) -> Dict[str, Any]:
    url = "https://en.wikipedia.org/api/rest_v1/page/summary/" + tittle
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    response = urllib.request.urlopen(req)
    raw_bytes = response.read()
    return json.loads(raw_bytes) #jason turns the bytes into python dictionary


def fetch_article_text(title: str) -> str:
    parameters = {
        "action": "query",
        "prop": "extracts",
        "explaintext": 1,
        "titles": title,
        "format": "json",
        "formatversion": 2,
    }
    url = "https://en.wikipedia.org/w/api.php?" + urllib.parse.urlencode(parameters)
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    data = json.loads(urllib.request.urlopen(req).read())
    page = data["query"]["pages"][0]
    return page["extract"]


def fetch_links(title: str) -> List[str]:
    """Titles of the main-namespace pages ``title`` links to, redirects resolved, sorted."""
    parameters: Dict[str, Any] = {
        "action": "query",
        "generator": "links",
        "titles": title,
        "gplnamespace": 0,
        "gpllimit": "max",
        "redirects": 1,          # a link to "Value-at-risk" lands on "Value at risk"
        "format": "json",
        "formatversion": 2,
    }
    targets: Set[str] = set()
    while True:
        url = "https://en.wikipedia.org/w/api.php?" + urllib.parse.urlencode(parameters)
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        data = json.loads(urllib.request.urlopen(req).read())
        for page in data.get("query", {}).get("pages", []):
            if not page.get("missing"):              # red links have no article
                targets.add(page["title"])
        if "continue" not in data:
            return sorted(targets)
        parameters.update(data["continue"])          # next batch of links

