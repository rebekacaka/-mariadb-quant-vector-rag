"""Score one ranked search result against a question's labels. Pure functions, no database.

- ``first_position(article_ids, wanted)``: the 1-based rank of the first chunk that belongs to
  ``wanted`` in a ranked list of article ids, or None if it never appears.
- ``verdict(correct_pos, rival_pos, k=5)``: ``"confused"`` if the rival article is in the top k
  and ranks above the correct one (or the correct one is not there); otherwise ``"found"`` if the
  correct article is in the top k; otherwise ``"missed"``.
- ``spread(values)``: mean, sample standard deviation, minimum and maximum of repeated
  measurements, so results are reported as a spread rather than one number.
- ``overlap_recall(found_ids, truth_ids)``: the share of the true top-k chunk ids that a search
  returned, used by the filtered-search experiment (``quantrag.filters``).

The first two rules define the atlas (``quantrag.atlas``). They are kept apart from the SQL so they
can be read and tested on their own; ``tests/test_metrics.py`` checks each case.

Usage (as a library):
    first_position([12, 40, 12, 7], 7)        # 4
    verdict(correct_pos=4, rival_pos=2)       # "confused"
"""

import statistics
from typing import Dict, List, Optional, Sequence

# finds the 1-based rank of the first passage belonging to the target article
# returns None if the article never shows up in the returned list
def first_position(article_ids: List[int], wanted: int) -> Optional[int]:
    position = 1
    for article_id in article_ids:
        if article_id == wanted:
            return position
        position = position + 1
    return None


# classifies a retrieval result for one question into confused, found, or missed
# checks if the rival ranked higher than the correct article inside the top k first
def verdict(correct_pos: Optional[int], rival_pos: Optional[int], k: int = 5) -> str:
    if rival_pos is not None and rival_pos <= k:
        if correct_pos is None or rival_pos < correct_pos:
            return "confused"
    if correct_pos is not None and correct_pos <= k:
        return "found"
    return "missed"


def overlap_recall(found_ids: Sequence[int], truth_ids: Sequence[int]) -> float:
    """Share of ``truth_ids`` that appear in ``found_ids``; 1.0 when the truth is empty.

    The denominator is the size of the truth, not of the result, so a search that returns fewer
    rows than asked for is penalised for the rows it did not return.
    """
    if not truth_ids:
        return 1.0
    return len(set(found_ids) & set(truth_ids)) / len(set(truth_ids))


def spread(values: Sequence[float]) -> Dict[str, float]:
    """Mean, sample standard deviation (0 for a single value), minimum and maximum."""
    if not values:
        raise ValueError("spread() needs at least one value")
    sd = statistics.stdev(values) if len(values) > 1 else 0.0
    return {"mean": statistics.mean(values), "sd": sd, "min": min(values), "max": max(values)}
