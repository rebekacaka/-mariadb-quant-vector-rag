"""Confidence intervals for the headline evaluation figures, from the committed per-question results.

``make eval`` writes one row per question (``results/run3.csv``, ``results/run4.csv``): its recall@10
against the exact search, whether the correct article was first (hit@1) or in the top 5 (hit@5),
and the time of the index and of the exact search. The README reports their means and medians. A
mean over 60 questions is itself uncertain: a different 60 questions would give a different value.
This module puts a 95% interval around each figure, so a reader can see how much of a difference
between two figures is noise.

How: a percentile bootstrap over the questions (``quantrag.metrics.bootstrap_interval``), 10,000
resamples, fixed seed, for each of the two evaluation runs. The same is done over the 20 index
builds of ``results/builds.csv`` for the mean recall@10 at each ``mhnsw_ef_search``, which is the
uncertainty of "the recall a fresh build gets".

Limits: the interval covers the sampling of questions (or builds), not a different corpus, model or
machine. Latency intervals describe one machine in one session.

Reads ``results/run3.csv``, ``results/run4.csv`` and ``results/builds.csv``; writes
``results/intervals.csv`` (columns source, measure, n, estimate, low, high). No database.

Usage: .venv-sql/bin/python -m quantrag.intervals   (or: make intervals)
"""

import csv
import statistics
from typing import Callable, Dict, List, Sequence, Tuple

from quantrag.metrics import bootstrap_interval

RUN_FILES = ["results/run3.csv", "results/run4.csv"]
BUILDS_FILE = "results/builds.csv"
OUT_FILE = "results/intervals.csv"
RESAMPLES = 10000
LEVEL = 0.95
SEED = 1

Statistic = Callable[[Sequence[float]], float]
# (column in the run file, name in the output, statistic): rates are means, times are medians,
# as in the README
RUN_MEASURES: List[Tuple[str, str, Statistic]] = [
    ("recall", "recall@10 mean", statistics.mean),
    ("hit1", "hit@1 mean", statistics.mean),
    ("hit5", "hit@5 mean", statistics.mean),
    ("index_ms", "index ms median", statistics.median),
    ("exact_ms", "exact ms median", statistics.median),
]


def read_rows(path: str) -> List[Dict[str, str]]:
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def column(rows: Sequence[Dict[str, str]], name: str) -> List[float]:
    return [float(row[name]) for row in rows]


def interval_row(source: str, measure: str, values: Sequence[float],
                 statistic: Statistic) -> Dict[str, str]:
    low, high = bootstrap_interval(values, statistic, resamples=RESAMPLES, level=LEVEL, seed=SEED)
    return {"source": source, "measure": measure, "n": str(len(values)),
            "estimate": f"{statistic(values):.4f}", "low": f"{low:.4f}", "high": f"{high:.4f}"}


def builds_by_ef(rows: Sequence[Dict[str, str]]) -> Dict[int, List[float]]:
    by_ef: Dict[int, List[float]] = {}
    for row in rows:
        by_ef.setdefault(int(row["ef_search"]), []).append(float(row["recall"]))
    return by_ef


def main() -> None:
    out: List[Dict[str, str]] = []
    for path in RUN_FILES:
        rows = read_rows(path)
        source = path.split("/")[-1].removesuffix(".csv")
        for name, measure, statistic in RUN_MEASURES:
            out.append(interval_row(source, measure, column(rows, name), statistic))
    for ef, recalls in sorted(builds_by_ef(read_rows(BUILDS_FILE)).items()):
        out.append(interval_row("builds", f"recall@10 mean, ef_search {ef}", recalls,
                                statistics.mean))
    with open(OUT_FILE, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["source", "measure", "n", "estimate", "low", "high"])
        writer.writeheader()
        writer.writerows(out)
    for row in out:
        print(f"{row['source']:7} {row['measure']:32} n={row['n']:>3}  {row['estimate']}  "
              f"[{row['low']}, {row['high']}]")
    print(f"wrote {OUT_FILE}")


if __name__ == "__main__":
    main()
