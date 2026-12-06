"""Load the links between corpus articles into ``article_links``, for ``--linked-from`` searches.

Wikipedia articles link to each other, and a link is a statement by an editor that two topics are
related. ``data_quant/links.jsonl`` (written by ``scripts/build_links.py``) holds, for each of the
204 articles, every article it links to. Most targets are outside our corpus; ``corpus_edges``
keeps only links whose target is also a corpus article, drops links of an article to itself, and
removes duplicates. The edges are then stored as pairs of ids in ``article_links``, whose primary
key ``(from_article_id, to_article_id)`` makes a second load add nothing (``INSERT IGNORE``).

Why it matters: with the edges in the database, "passages near my question, but only from articles
that *Value at risk* links to" is one SQL statement, a vector search combined with a relational
condition on another table (``quantrag.queries``, ``--linked-from``).

Reads ``data_quant/links.jsonl``; writes ``article_links`` in one transaction, refreshes its
statistics with ``ANALYZE TABLE`` for the same reason as ``quantrag.ingest`` (the optimizer should
not plan the ``--linked-from`` filter from statistics of an empty table) and prints the number of
edges. ``corpus_edges`` has no database imports, so it is unit tested (``tests/test_links.py``).

Usage: .venv/bin/python -m quantrag.links   (or: make links; part of make setup)
"""

import json
from typing import Dict, Iterable, List, Set, Tuple

LINKS_FILE = "data_quant/links.jsonl"

ANALYZE_SQL = "ANALYZE TABLE article_links"

# titles are bound parameters; ids are looked up in the same statement, so nothing is assembled
INSERT_EDGE_SQL = """
INSERT IGNORE INTO article_links (from_article_id, to_article_id)
SELECT f.article_id, t.article_id
FROM articles f JOIN articles t
WHERE f.title = %s AND t.title = %s
"""
COUNT_SQL = "SELECT COUNT(*) FROM article_links"
TITLES_SQL = "SELECT title FROM articles"


def read_links(path: str) -> Dict[str, List[str]]:
    """``{from title: [target titles]}`` from the JSON-lines snapshot."""
    links: Dict[str, List[str]] = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                record = json.loads(line)
                links[record["from"]] = list(record["to"])
    return links


def corpus_edges(links: Dict[str, List[str]], corpus: Iterable[str]) -> List[Tuple[str, str]]:
    """Edges between corpus titles only, without self-links or duplicates, in a stable order."""
    titles: Set[str] = set(corpus)
    edges: Set[Tuple[str, str]] = set()
    for source, targets in links.items():
        if source not in titles:
            continue
        for target in targets:
            if target in titles and target != source:
                edges.add((source, target))
    return sorted(edges)


def main() -> None:
    from quantrag.db import connect          # imported here so the pure functions need no driver

    conn = connect()
    with conn.cursor() as cursor:
        cursor.execute(TITLES_SQL)
        corpus = [row[0] for row in cursor.fetchall()]
        edges = corpus_edges(read_links(LINKS_FILE), corpus)
        cursor.executemany(INSERT_EDGE_SQL, edges)
        conn.commit()
        cursor.execute(ANALYZE_SQL)
        cursor.fetchall()
        cursor.execute(COUNT_SQL)
        row = cursor.fetchone()
    conn.close()
    print(f"{len(edges)} edges between corpus articles; article_links now has {row[0] if row else 0} rows")


if __name__ == "__main__":
    main()
