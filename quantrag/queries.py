"""Every search statement of the project, as fixed SQL text, and the parameters each one takes.

This is the file to read to learn how MariaDB answers a vector search with relational conditions.
There is one statement per mode and strategy, each a single SQL statement that can be pasted into
the SQL client with a stored vector in ``@q`` (``sql/examples.sql`` shows the same text):

- ``VECTOR_SQL``: the k nearest chunks, taken in a derived table so the HNSW vector index answers
  them, then joined to ``articles``. This is the fast, approximate form: the ``LIMIT`` reaches the
  index. Written as a plain join with no derived table, the index was still used on our build but
  the search became exact and 12 to 14 times slower at the default ``mhnsw_ef_search`` (about
  2.8 ms against 0.2 ms; ``quantrag.join_path``, ``make join-path``, ``results/join_path.csv``).
- ``FILTERED_INDEX_SQL`` (strategy *index*): the filter sits in the ``WHERE`` and the optimizer
  is free to choose. MariaDB 11.8 reads the vector index in distance order and drops the rows the
  filter rejects (``EXPLAIN``: ``key = embedding``, ``Using where``). Straight after a load, before
  ``ANALYZE TABLE``, it reads the matching articles first instead, an exact search
  (``quantrag.plan_stats``, FINDINGS.md "Query traps"). Whether the index plan still returns the true top k under a selective filter is what
  ``quantrag.filters`` measures.
- ``FILTERED_EXACT_SQL`` (strategy *exact*): the same statement with ``IGNORE INDEX (embedding)``,
  so every admitted chunk is compared with the question. Exact by construction, and the ground
  truth of the experiment, but its cost grows with the number of rows scanned.
- ``FILTERED_OVERSAMPLE_SQL`` (strategy *oversample*): take the N nearest chunks through the
  index (N = k x oversample factor) in a derived table, then filter those. A selective filter can
  leave fewer than k rows, or miss true neighbours that were not among the N.

A trap worth knowing (FINDINGS.md, "Query traps"): the vector index serves ``ORDER BY`` only when the sort
key is the bare distance function. ``ORDER BY ROUND(VEC_DISTANCE_COSINE(...), 3)`` (or an alias of
it) turns the plan into a full scan and sort. Round in the ``SELECT`` list, never in the sort key.
- ``HYBRID_SEARCH_SQL``: vector and ``FULLTEXT`` rankings merged by reciprocal rank fusion inside
  one statement, as in ``quantrag.atlas`` but returning titles and passages.
- ``DIVERSE_SQL``: at most one passage per article. The 50 nearest chunks come from the index in
  a derived table, ``ROW_NUMBER() OVER (PARTITION BY article_id ORDER BY distance)`` numbers the
  chunks of each article, and only each article's best chunk is kept. Long articles have many
  chunks, so a plain top 5 can be filled by one article; this mode shows 5 different articles
  (``quantrag.diversity``, ``make diversity``, measures whether that helps).

The third filter, ``--linked-from TITLE``, keeps passages of articles that the article TITLE links
to on Wikipedia (``article_links``, loaded by ``quantrag.links``): an ``EXISTS`` subquery on a
third table, in the same statement as the vector search.

How the filters stay safe and fixed: each filter is written once as ``(%s IS NULL OR <predicate>)``
and its value is bound twice. An absent filter is bound as NULL, which makes the condition true.
So the SQL text never changes with the user's flags; only bound parameters do. PyMySQL escapes the
values on the client and sends ``(NULL IS NULL OR ...)``, which the optimizer folds away.

Every statement returns the same five columns: title, section, score (cosine distance, or the RRF
score for hybrid), chunk_text, chunk_id.

This module has no database imports, so the parameter builders are unit tested in
``tests/test_queries.py``.

Usage (as a library):
    from quantrag.queries import FILTERED_INDEX_SQL, filtered_params
    cursor.execute(FILTERED_INDEX_SQL, filtered_params(vector, "risk", None, 5))
"""

from typing import Any, Dict, List, Optional, Sequence, Tuple

# the vector is always bound as MariaDB's binary VECTOR (converted once with VEC_FromText),
# so the conversion is not repeated per row; see the trap "VEC_FromText inside ORDER BY" in FINDINGS.md
VECTOR_SQL = """
SELECT a.title, n.section, n.distance, n.chunk_text, n.chunk_id
FROM (
    SELECT chunk_id, article_id, section, chunk_text,
           VEC_DISTANCE_COSINE(embedding, %s) AS distance
    FROM chunks
    ORDER BY distance
    LIMIT %s
) AS n
JOIN articles a ON a.article_id = n.article_id
ORDER BY n.distance
"""

# we chose one statement with "(%s IS NULL OR ...)" over gluing WHERE fragments together per flag,
# because the SQL text then never depends on user input and can be shown verbatim in the tutorial,
# at the cost of binding each filter value twice
FILTERED_INDEX_SQL = """
SELECT a.title, c.section, VEC_DISTANCE_COSINE(c.embedding, %s) AS distance,
       c.chunk_text, c.chunk_id
FROM chunks c
JOIN articles a ON a.article_id = c.article_id
WHERE (%s IS NULL OR a.category = %s)
  AND (%s IS NULL OR c.word_count >= %s)
  AND (%s IS NULL OR EXISTS (SELECT 1 FROM article_links l
                             JOIN articles s ON s.article_id = l.from_article_id
                             WHERE s.title = %s AND l.to_article_id = c.article_id))
ORDER BY distance
LIMIT %s
"""

# IGNORE INDEX is the documented way to force the exact scan; it is the experiment's ground truth
FILTERED_EXACT_SQL = """
SELECT a.title, c.section, VEC_DISTANCE_COSINE(c.embedding, %s) AS distance,
       c.chunk_text, c.chunk_id
FROM chunks c IGNORE INDEX (embedding)
JOIN articles a ON a.article_id = c.article_id
WHERE (%s IS NULL OR a.category = %s)
  AND (%s IS NULL OR c.word_count >= %s)
  AND (%s IS NULL OR EXISTS (SELECT 1 FROM article_links l
                             JOIN articles s ON s.article_id = l.from_article_id
                             WHERE s.title = %s AND l.to_article_id = c.article_id))
ORDER BY distance
LIMIT %s
"""

FILTERED_OVERSAMPLE_SQL = """
SELECT a.title, n.section, n.distance, n.chunk_text, n.chunk_id
FROM (
    SELECT chunk_id, article_id, section, chunk_text, word_count,
           VEC_DISTANCE_COSINE(embedding, %s) AS distance
    FROM chunks
    ORDER BY distance
    LIMIT %s
) AS n
JOIN articles a ON a.article_id = n.article_id
WHERE (%s IS NULL OR a.category = %s)
  AND (%s IS NULL OR n.word_count >= %s)
  AND (%s IS NULL OR EXISTS (SELECT 1 FROM article_links l
                             JOIN articles s ON s.article_id = l.from_article_id
                             WHERE s.title = %s AND l.to_article_id = n.article_id))
ORDER BY n.distance
LIMIT %s
"""

# same fusion as quantrag.atlas.HYBRID_SQL (50 candidates per list, RRF constant 60, fixed before
# the first measurement), but the last step returns passages instead of article ids
HYBRID_SEARCH_SQL = """
WITH vec AS (
  SELECT chunk_id, ROW_NUMBER() OVER (ORDER BY distance) AS pos
  FROM (SELECT chunk_id, VEC_DISTANCE_COSINE(embedding, %s) AS distance
        FROM chunks ORDER BY distance LIMIT 50) AS v
),
kw AS (
  SELECT chunk_id, ROW_NUMBER() OVER (ORDER BY score DESC, chunk_id) AS pos
  FROM (SELECT chunk_id, MATCH(chunk_text) AGAINST (%s) AS score
        FROM chunks WHERE MATCH(chunk_text) AGAINST (%s)
        ORDER BY score DESC, chunk_id LIMIT 50) AS k
),
fused AS (
  SELECT chunk_id, SUM(1e0 / (60 + pos)) AS rrf
  FROM (SELECT chunk_id, pos FROM vec
        UNION ALL
        SELECT chunk_id, pos FROM kw) AS both_lists
  GROUP BY chunk_id
)
SELECT a.title, c.section, fused.rrf, c.chunk_text, c.chunk_id
FROM fused
JOIN chunks c ON c.chunk_id = fused.chunk_id
JOIN articles a ON a.article_id = c.article_id
ORDER BY fused.rrf DESC, fused.chunk_id
LIMIT %s
"""

# one passage per article among the DIVERSE_CANDIDATES nearest chunks; the window
# function runs on those 50 rows only, the derived table keeps the vector index (EXPLAIN checked)
DIVERSE_SQL = """
SELECT a.title, ranked.section, ranked.distance, ranked.chunk_text, ranked.chunk_id
FROM (
    SELECT n.*, ROW_NUMBER() OVER (PARTITION BY n.article_id ORDER BY n.distance, n.chunk_id) AS rn
    FROM (
        SELECT chunk_id, article_id, section, chunk_text,
               VEC_DISTANCE_COSINE(embedding, %s) AS distance
        FROM chunks
        ORDER BY distance
        LIMIT %s
    ) AS n
) AS ranked
JOIN articles a ON a.article_id = ranked.article_id
WHERE ranked.rn = 1
ORDER BY ranked.distance, ranked.chunk_id
LIMIT %s
"""

CATEGORIES_SQL = "SELECT DISTINCT category FROM articles ORDER BY category"
TITLE_EXISTS_SQL = "SELECT COUNT(*) FROM articles WHERE title = %s"

# how many chunks a filter admits; same two predicates as the filtered statements
ADMITTED_SQL = """
SELECT COUNT(*)
FROM chunks c
JOIN articles a ON a.article_id = c.article_id
WHERE (%s IS NULL OR a.category = %s)
  AND (%s IS NULL OR c.word_count >= %s)
  AND (%s IS NULL OR EXISTS (SELECT 1 FROM article_links l
                             JOIN articles s ON s.article_id = l.from_article_id
                             WHERE s.title = %s AND l.to_article_id = c.article_id))
"""

# chunks the diverse mode chooses from; fixed before quantrag.diversity was run
DIVERSE_CANDIDATES = 50

# oversample factor of the oversample strategy: 5 x 20 = 100 candidates from the index
DEFAULT_OVERSAMPLE = 20


def filter_params(category: Optional[str], min_words: Optional[int],
                  linked_from: Optional[str] = None) -> Tuple[Any, ...]:
    """The six bound values of the three ``(%s IS NULL OR ...)`` filters; None means no filter."""
    return (category, category, min_words, min_words, linked_from, linked_from)


def vector_params(vector: bytes, k: int) -> Tuple[Any, ...]:
    return (vector, k)


def filtered_params(vector: bytes, category: Optional[str], min_words: Optional[int],
                    k: int, linked_from: Optional[str] = None) -> Tuple[Any, ...]:
    """Parameters for ``FILTERED_INDEX_SQL`` and ``FILTERED_EXACT_SQL``."""
    return (vector,) + filter_params(category, min_words, linked_from) + (k,)


def oversample_params(vector: bytes, candidates: int, category: Optional[str],
                      min_words: Optional[int], k: int,
                      linked_from: Optional[str] = None) -> Tuple[Any, ...]:
    """Parameters for ``FILTERED_OVERSAMPLE_SQL``: ``candidates`` nearest chunks, then the filter."""
    if candidates < k:
        raise ValueError(f"candidates ({candidates}) must be at least k ({k})")
    return (vector, candidates) + filter_params(category, min_words, linked_from) + (k,)


def hybrid_params(vector: bytes, text: str, k: int) -> Tuple[Any, ...]:
    return (vector, text, text, k)


def diverse_params(vector: bytes, k: int, candidates: int = DIVERSE_CANDIDATES) -> Tuple[Any, ...]:
    """Parameters for ``DIVERSE_SQL``: ``k`` articles from the ``candidates`` nearest chunks."""
    if candidates < k:
        raise ValueError(f"candidates ({candidates}) must be at least k ({k})")
    return (vector, candidates, k)


def uses_vector_index(plan: Sequence[Dict[str, Any]]) -> bool:
    """True if any row of an ``EXPLAIN`` (as dicts keyed by column name) uses the vector index.

    The vector index is named after its column, ``embedding``; ``key`` is the index MariaDB chose.
    """
    for row in plan:
        if "embedding" in str(row.get("key") or "").split(","):
            return True
    return False


def plan_rows(columns: Sequence[str], rows: Sequence[Tuple[Any, ...]]) -> List[Dict[str, Any]]:
    """Turn ``EXPLAIN`` output (column names from ``cursor.description``) into dicts."""
    return [dict(zip(columns, row)) for row in rows]
