"""Read the corpus title list, ``data_quant/corpus_titles.txt``: the file that decides which
Wikipedia articles are in the project.

The file groups titles under theme headers, and the number is how many titles follow::

    # risk (27)
    Value at risk
    Expected shortfall
    ...

- ``load_titles(path)`` returns the titles in file order, skipping blank lines and ``#`` lines.
  ``scripts/build_corpus.py`` uses it to know which articles to download.
- ``load_categories(path)`` returns ``{title: theme}``, for example ``{"Value at risk": "risk"}``.
  ``quantrag.ingest`` uses it to fill ``articles.category``, the column a category filter
  searches on.

This module only reads a local file, so it is kept apart from ``quantrag.fetch``, which is the
only module that uses the network.

Usage (as a library):
    from quantrag.corpus import load_categories
    themes = load_categories("data_quant/corpus_titles.txt")
"""

from typing import Dict, List


def load_titles(path: str) -> List[str]:
    titles = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line == "" or line.startswith("#"):  #this is to skip lines which are not tittles 
                continue
            titles.append(line)
    return titles

def load_categories(path: str) -> Dict[str, str]:
    categories = {}
    category = None
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line == "":
                continue
            if line.startswith("#"):          # theme line, e.g. "# risk (27)"
                category = line.lstrip("# ").split("(")[0].strip()
            else:
                categories[line] = category
    return categories

