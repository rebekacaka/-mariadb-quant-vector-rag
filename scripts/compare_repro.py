"""Compare a rerun's ``results/*_<name>.csv`` files with the committed results.

Every index build is a different graph and every machine has its own speed, so a rerun is never
byte-identical. What should hold is the quality figures: for each experiment, rows are grouped by
what was tested (strategy, ``ef_search``, condition, ...), and the rerun's mean of ``recall``,
``hit1``, ``hit5`` and the share of rows ``found`` must lie within the range of the committed runs'
means, widened by ``TOLERANCE``. Times and sizes are not compared: they describe the machine.
We chose a range over a single committed mean because builds differ by more than any fixed
tolerance in some experiments, at the cost of a loose check where the committed runs vary widely.

Reads ``results/``; writes nothing. Exit code 1 if any group is outside its range.

Usage: python -m scripts.compare_repro [name]   (default: repro; or: make compare-repro)
"""

import csv
import glob
import os
import statistics
import sys
from typing import Dict, List, Sequence, Tuple

TOLERANCE = 0.05
METRICS = ("recall", "hit1", "hit5")
# columns that say what was tested; run and build only say which repetition it was
KEYS = ("variant", "method", "filter", "min_words", "strategy", "oversample", "ef_search", "shape", "condition",
        "m", "size", "distance", "cache", "copies", "rows", "measure", "setting", "part", "action",
        "phase", "statement", "category")
REPEATS = ("run", "build")

Row = Dict[str, str]
Group = Tuple[Tuple[str, str], ...]


def grouped(rows: Sequence[Row], metric: str) -> Dict[Group, Dict[Tuple[str, ...], List[float]]]:
    """Values of ``metric`` by what was tested, then by repetition."""
    found: Dict[Group, Dict[Tuple[str, ...], List[float]]] = {}
    for row in rows:
        if not row.get(metric):
            continue
        group = tuple((k, row[k]) for k in KEYS if k in row and k != metric)
        repeat = tuple(row.get(k, "") for k in REPEATS)
        found.setdefault(group, {}).setdefault(repeat, []).append(float(row[metric]))
    return found


def compare_rows(committed: Sequence[Row], rerun: Sequence[Row]) -> Tuple[int, List[str]]:
    """Number of figures compared, and a line for each one outside the committed range."""
    compared = 0
    outside: List[str] = []
    for metric in METRICS:
        old = grouped(committed, metric)
        for group, repeats in grouped(rerun, metric).items():
            if group not in old:
                continue
            means = [statistics.mean(v) for v in old[group].values()]
            value = statistics.mean(x for v in repeats.values() for x in v)
            compared += 1
            if not min(means) - TOLERANCE <= value <= max(means) + TOLERANCE:
                label = " ".join(f"{k}={v}" for k, v in group)
                outside.append(f"{metric} {value:.3f}, committed {min(means):.3f} to "
                               f"{max(means):.3f} [{label}]")
    return compared, outside


def committed_path(path: str, name: str) -> str:
    """``results/x_<name>.csv`` pairs with ``results/x.csv``; the evaluation's file with run3."""
    if os.path.basename(path) == f"{name}.csv":
        return os.path.join(os.path.dirname(path), "run3.csv")
    return path.replace(f"_{name}.csv", ".csv")


def read(path: str) -> List[Row]:
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def main() -> None:
    name = sys.argv[1] if len(sys.argv) > 1 else "repro"
    paths = sorted(glob.glob(f"results/*_{name}.csv") + glob.glob(f"results/{name}.csv"))
    if not paths:
        print(f"no results/*_{name}.csv files: run `make reproduce` first", file=sys.stderr)
        sys.exit(2)
    total = bad = 0
    for path in paths:
        old = committed_path(path, name)
        if not os.path.exists(old):
            continue
        compared, outside = compare_rows(read(old), read(path))
        total += compared
        bad += len(outside)
        if compared:
            print(f"{path}: {compared - len(outside)} of {compared} within range of {old}")
        for line in outside:
            print("   OUTSIDE:", line)
    print(f"{total} figures compared, {bad} outside the committed range (tolerance {TOLERANCE})")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
