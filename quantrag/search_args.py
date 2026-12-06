"""Parse and check the command line of ``python -m quantrag.search`` (flags listed in the README, "Ask one question").

Kept apart from ``quantrag.search`` so that every rule about flags can be unit tested without a
database or the embedding model (``tests/test_search_args.py``). What it enforces:

- ``QUESTION`` is required (all remaining words, joined with spaces); empty means usage and exit 2;
- ``--k`` is between 1 and 100; ``--min-words`` is 0 or more; ``--linked-from`` names an article
  (whether it exists is checked against the database, like ``--category``);
- ``--mode hybrid`` takes no filter: fusing a filtered vector list with an unfiltered keyword list
  would silently mix filtered and unfiltered results, so it is refused with exit 2;
- ``--mode diverse`` (one passage per article) takes no filter either, and ``--k`` at most 50,
  the number of nearest chunks it picks articles from;
- ``--strategy`` applies only when a filter is given; it says how the filter is applied
  (``quantrag.queries``): ``index`` (filter in the statement, the optimizer may use the vector
  index), ``exact`` (scan without the index), ``oversample`` (N nearest through the index, then
  filter; can return fewer than k rows) or ``auto`` (the default, chosen by ``make filters``:
  the same as ``index``).
- ``--embedder`` says how the question is turned into a vector: ``sentence-transformers`` (the
  library the passages were embedded with; needs PyTorch), ``onnx`` (the same model's ONNX export,
  ``quantrag.onnx_embedding``; no PyTorch) or ``auto`` (the default: sentence-transformers if it is
  installed, otherwise onnx; ``choose_embedder``).

Whether a ``--category`` exists is checked later against the database, because the list of
categories lives there.

Usage (as a library):
    from quantrag.search_args import parse_args
    args = parse_args(["--category", "risk", "--explain", "what", "is", "value", "at", "risk"])
"""

import argparse
from dataclasses import dataclass
from typing import List, Optional, Sequence

from quantrag.queries import DIVERSE_CANDIDATES

MODES = ["vector", "hybrid", "diverse"]
STRATEGIES = ["auto", "exact", "index", "oversample"]
EMBEDDERS = ["auto", "sentence-transformers", "onnx"]
MAX_K = 100


@dataclass(frozen=True)
class SearchArgs:
    question: str
    k: int
    mode: str
    category: Optional[str]
    min_words: Optional[int]
    strategy: str
    explain: bool
    linked_from: Optional[str] = None
    embedder: str = "auto"

    @property
    def filtered(self) -> bool:
        return (self.category is not None or self.min_words is not None
                or self.linked_from is not None)


def _k(text: str) -> int:
    value = int(text)
    if not 1 <= value <= MAX_K:
        raise argparse.ArgumentTypeError(f"must be between 1 and {MAX_K}")
    return value


def _min_words(text: str) -> int:
    value = int(text)
    if value < 0:
        raise argparse.ArgumentTypeError("must be 0 or more")
    return value


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m quantrag.search",
        description="Search 204 quantitative-finance Wikipedia articles by meaning, in MariaDB.",
        epilog='example: python -m quantrag.search --category risk --explain "what is value at risk"',
    )
    parser.add_argument("question", nargs="*", metavar="QUESTION", help="the question, in plain words")
    parser.add_argument("--k", type=_k, default=5, help="number of passages (1-100, default 5)")
    parser.add_argument("--mode", choices=MODES, default="vector",
                        help="vector: nearest passages; hybrid: vector + FULLTEXT fused by RRF; "
                             "diverse: one passage per article")
    parser.add_argument("--category", help="only articles in this theme, e.g. risk")
    parser.add_argument("--min-words", type=_min_words, dest="min_words",
                        help="only passages of at least N words")
    parser.add_argument("--linked-from", dest="linked_from", metavar="TITLE",
                        help="only articles that the article TITLE links to on Wikipedia")
    parser.add_argument("--strategy", choices=STRATEGIES, default="auto",
                        help="how a filter is applied (default auto = index)")
    parser.add_argument("--embedder", choices=EMBEDDERS, default="auto",
                        help="how the question is embedded: sentence-transformers (needs PyTorch), "
                             "onnx (no PyTorch, same vectors) or auto (the first one installed)")
    parser.add_argument("--explain", action="store_true",
                        help="print the query plan and whether the vector index is used")
    return parser


def choose_embedder(requested: str, sentence_transformers_installed: bool) -> str:
    """The embedder to use. ``auto`` prefers sentence-transformers, the library the stored passage
    vectors were made with, and falls back to the ONNX export when PyTorch is not installed
    (``make setup-sql``); an explicit choice is kept even if it then fails to import."""
    if requested != "auto":
        return requested
    return "sentence-transformers" if sentence_transformers_installed else "onnx"


def parse_args(argv: Sequence[str]) -> SearchArgs:
    """Parse ``argv`` (without the program name). Exits with code 2 on a usage error."""
    parser = build_parser()
    ns = parser.parse_args(list(argv))
    words: List[str] = ns.question
    question = " ".join(words).strip()
    if not question:
        parser.error("a QUESTION is required")
    args = SearchArgs(question=question, k=ns.k, mode=ns.mode, category=ns.category,
                      min_words=ns.min_words, strategy=ns.strategy, explain=ns.explain,
                      linked_from=ns.linked_from, embedder=ns.embedder)
    if args.mode in ("hybrid", "diverse") and args.filtered:
        parser.error(f"--mode {args.mode} does not take --category, --min-words or --linked-from")
    if args.mode == "diverse" and args.k > DIVERSE_CANDIDATES:
        parser.error(f"--mode diverse takes --k up to {DIVERSE_CANDIDATES}")
    return args
