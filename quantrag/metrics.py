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
- ``bootstrap_interval(values, statistic)``: a percentile bootstrap confidence interval for a
  statistic (mean, median) of per-question values, used by ``quantrag.intervals``.

The first two rules define the atlas (``quantrag.atlas``). They are kept apart from the SQL so they
can be read and tested on their own; ``tests/test_metrics.py`` checks each case.

Usage (as a library):
    first_position([12, 40, 12, 7], 7)        # 4
    verdict(correct_pos=4, rival_pos=2)       # "confused"
"""

import math
import random
import statistics
from typing import Callable, Dict, List, Optional, Sequence, Set, Tuple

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


def one_per_article(article_ids: Sequence[int]) -> List[int]:
    """The ranked list with each article kept only at its first (best) position.

    The pure-Python counterpart of ``queries.DIVERSE_SQL``, used to check it and in tests.
    """
    seen: Set[int] = set()
    kept: List[int] = []
    for article_id in article_ids:
        if article_id not in seen:
            seen.add(article_id)
            kept.append(article_id)
    return kept


def sign_test(fixed: int, broke: int) -> float:
    """Two-sided exact sign test p-value for ``fixed`` vs ``broke`` paired changes.

    Under the null hypothesis a changed question is equally likely to be fixed or broken, so the
    smaller count follows Binomial(n, 1/2) with n = fixed + broke. Ties (unchanged questions) are
    left out, as the sign test prescribes. Returns 1.0 when nothing changed.
    """
    if fixed < 0 or broke < 0:
        raise ValueError("counts must be 0 or more")
    n = fixed + broke
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(fixed, broke) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def spread(values: Sequence[float]) -> Dict[str, float]:
    """Mean, sample standard deviation (0 for a single value), minimum and maximum."""
    if not values:
        raise ValueError("spread() needs at least one value")
    sd = statistics.stdev(values) if len(values) > 1 else 0.0
    return {"mean": statistics.mean(values), "sd": sd, "min": min(values), "max": max(values)}


def bootstrap_interval(values: Sequence[float], statistic: Callable[[Sequence[float]], float],
                       resamples: int = 10000, level: float = 0.95,
                       seed: int = 1) -> Tuple[float, float]:
    """Percentile bootstrap interval of ``statistic(values)``.

    Draws ``resamples`` samples of the same size with replacement, computes the statistic on each,
    and returns the (1 - level) / 2 and (1 + level) / 2 quantiles of those results. We chose the
    bootstrap over a normal-theory interval because recall and hit rates per question are bounded
    and lumpy (hit@1 is 0 or 1) and latencies are skewed, at the cost of an interval that is itself
    approximate for 60 values. A fixed ``seed`` makes the interval the same on every run.
    """
    if not values:
        raise ValueError("bootstrap_interval() needs at least one value")
    if not 0 < level < 1:
        raise ValueError("level must be between 0 and 1")
    if resamples < 1:
        raise ValueError("resamples must be 1 or more")
    rng = random.Random(seed)
    n = len(values)
    estimates = sorted(statistic([values[rng.randrange(n)] for _ in range(n)])
                       for _ in range(resamples))
    low_index = int(math.floor((1 - level) / 2 * (resamples - 1)))
    high_index = int(math.ceil((1 + level) / 2 * (resamples - 1)))
    return estimates[low_index], estimates[high_index]
