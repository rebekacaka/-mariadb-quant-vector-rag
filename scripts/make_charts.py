"""Draw the README charts from the committed results files, so every chart traces to a CSV.

Reads only ``results/*.csv`` (no database, no model) and writes four PNG files to ``img/``:

- ``img/ef_sweep.png``: recall@10 and median query time against ``mhnsw_ef_search``
  (``results/sweep.csv``, 5 runs; the bars show the lowest and highest run);
- ``img/m_sweep.png``: recall@10 against ``mhnsw_ef_search`` for HNSW ``M`` 6, 16 and 32
  (``results/m_sweep.csv``, 10 builds per ``M``; the bars show the worst and best build);
- ``img/atlas.png``: found / confused / missed per question category, vector vs hybrid
  (``results/atlas.csv``);
- ``img/filters.png``: recall@5 of filtered search against the share of passages the filter
  admits, per strategy (``results/filters.csv``, 2 runs; the bars show both runs).

Why it matters: a chart shows at a glance what the README tables say in numbers, and because it
is drawn by a script from the results files, regenerating the results and then the charts cannot
leave a stale picture behind. Time and recall get separate panels rather than two y-axes, and
every line is labelled at its end as well as in the legend, so no series is told apart by colour
alone. Colours are a fixed categorical order checked for colour-blind separation.

Usage: .venv/bin/python -m scripts.make_charts   (or: make charts)
"""

import csv
import os
import statistics
from collections import Counter, defaultdict
from typing import Dict, List, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")                       # draw to files; no display needed
import matplotlib.pyplot as plt  # noqa: E402  (must follow the backend choice)
from matplotlib.axes import Axes  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

OUT_DIR = "img"
# fixed categorical order (blue, orange, aqua, yellow); a series keeps its colour in every chart
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]
NEUTRAL = "#b4b4b4"
TEXT = "#191919"
TEXT_SECONDARY = "#666666"
GRID = "#e6e6e6"
MARKERS = ["o", "s", "^", "D"]

Row = Dict[str, str]


def read(path: str) -> List[Row]:
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def style(ax: Axes, title: str, xlabel: str, ylabel: str) -> None:
    ax.set_title(title, loc="left", fontsize=11, color=TEXT)
    ax.set_xlabel(xlabel, color=TEXT_SECONDARY)
    ax.set_ylabel(ylabel, color=TEXT_SECONDARY)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT_SECONDARY)


def summary(values: Sequence[float]) -> Tuple[float, float, float]:
    """Mean, and the distance down to the minimum and up to the maximum (for error bars)."""
    mean = statistics.mean(values)
    return mean, mean - min(values), max(values) - mean


def line_with_range(ax: Axes, xs: List[float], groups: List[List[float]], slot: int, label: str,
                    end_label: bool = True, at_start: bool = False) -> None:
    stats = [summary(g) for g in groups]
    ys = [s[0] for s in stats]
    ax.errorbar(xs, ys, yerr=[[s[1] for s in stats], [s[2] for s in stats]],
                color=SERIES[slot], marker=MARKERS[slot], markersize=6, linewidth=2,
                capsize=3, elinewidth=1, label=label)
    if end_label:
        i, dx, align = (0, -8, "right") if at_start else (-1, 6, "left")
        ax.annotate(label, (xs[i], ys[i]), xytext=(dx, 0), textcoords="offset points",
                    va="center", ha=align, fontsize=9, color=TEXT)


def ef_sweep() -> str:
    rows = read("results/sweep.csv")
    efs = sorted({int(r["ef_search"]) for r in rows})
    recall = [[float(r["recall"]) for r in rows if int(r["ef_search"]) == ef] for ef in efs]
    ms = [[float(r["median_ms"]) for r in rows if int(r["ef_search"]) == ef] for ef in efs]
    runs = len({r["run"] for r in rows})

    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4))
    line_with_range(left, [float(e) for e in efs], recall, 0, "recall@10", end_label=False)
    style(left, "Recall@10 against an exact scan", "mhnsw_ef_search", "recall@10")
    line_with_range(right, [float(e) for e in efs], ms, 0, "median ms", end_label=False)
    style(right, "Median time per query", "mhnsw_ef_search", "milliseconds")
    for ax in (left, right):
        ax.set_xscale("log", base=2)
        ax.set_xticks(efs, [str(e) for e in efs])
    right.set_ylim(bottom=0)
    fig.suptitle(f"mhnsw_ef_search sweep, M=6, 60 questions, {runs} runs (bars: lowest to highest run)",
                 x=0.01, ha="left", fontsize=10, color=TEXT_SECONDARY)
    return save(fig, "ef_sweep.png")


def m_sweep() -> str:
    rows = read("results/m_sweep.csv")
    efs = sorted({int(r["ef_search"]) for r in rows})
    ms_values = sorted({int(r["m"]) for r in rows})
    builds = len({(r["run"], r["build"]) for r in rows})

    fig, ax = plt.subplots(figsize=(7, 4.2))
    for slot, m in enumerate(ms_values):
        groups = [[float(r["recall"]) for r in rows if int(r["m"]) == m and int(r["ef_search"]) == ef]
                  for ef in efs]
        # labelled at ef 10, where the lines are furthest apart (they meet near 1.0 at ef 80)
        line_with_range(ax, [float(e) for e in efs], groups, slot, f"M={m}", at_start=True)
    style(ax, f"Recall@10 by HNSW M, {builds} fresh builds each (bars: worst to best build)",
          "mhnsw_ef_search", "recall@10")
    ax.set_xscale("log", base=2)
    ax.set_xticks(efs, [str(e) for e in efs])
    ax.set_xlim(efs[0] * 0.6, efs[-1] * 1.2)
    ax.legend(frameon=False, loc="lower right")
    return save(fig, "m_sweep.png")


def atlas() -> str:
    rows = read("results/atlas.csv")
    categories = sorted({r["category"] for r in rows})
    verdicts = [("found", SERIES[0]), ("confused", SERIES[1]), ("missed", NEUTRAL)]
    counts: Dict[Tuple[str, str], Counter[str]] = defaultdict(Counter)
    for r in rows:
        counts[(r["category"], r["method"])][r["verdict"]] += 1

    labels: List[str] = []
    for category in categories:
        for method in ("vector", "hybrid"):
            labels.append(f"{category}  {method}")
    fig, ax = plt.subplots(figsize=(8, 5))
    y_positions = list(range(len(labels)))[::-1]
    left = [0.0] * len(labels)
    for verdict_name, colour in verdicts:
        widths = [float(counts[(c, m)][verdict_name]) for c in categories for m in ("vector", "hybrid")]
        bars = ax.barh(y_positions, widths, left=left, color=colour, edgecolor="white",
                       linewidth=2, height=0.7, label=verdict_name)
        for bar, width in zip(bars, widths):
            if width >= 2:                   # label segments wide enough to hold the number
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_y() + bar.get_height() / 2,
                        str(int(width)), ha="center", va="center", fontsize=8, color=TEXT)
        left = [a + b for a, b in zip(left, widths)]
    ax.set_yticks(y_positions, labels)
    style(ax, "Verdicts per question category (12 questions each)", "questions", "")
    ax.grid(False)
    ax.legend(frameon=False, ncols=3, loc="upper left", bbox_to_anchor=(0, -0.1))
    return save(fig, "atlas.png")


def filters() -> str:
    """One row per filter (most selective at the top), one dot per strategy: the filters are
    different conditions, not points on a scale, so they are not joined by lines."""
    rows = [r for r in read("results/filters.csv") if int(r["ef_search"]) == 20]
    series = [("index", "0", "filter in the statement"),
              ("oversample", "20", "100 nearest, then filter"),
              ("oversample", "4", "20 nearest, then filter")]
    shares = {r["filter"]: float(r["selectivity"]) for r in rows}
    names = sorted(shares, key=lambda name: shares[name], reverse=True)   # least selective at bottom
    fig, ax = plt.subplots(figsize=(8, 5))
    offsets = [0.22, 0.0, -0.22]                 # keep equal dots in one row apart
    for slot, (strategy, factor, label) in enumerate(series):
        xs: List[float] = []
        ys: List[float] = []
        for y, name in enumerate(names):
            values = [float(r["recall"]) for r in rows
                      if r["filter"] == name and r["strategy"] == strategy and r["oversample"] == factor]
            xs.append(statistics.mean(values))
            ys.append(y + offsets[slot])
        ax.scatter(xs, ys, s=50, color=SERIES[slot], marker=MARKERS[slot], label=label,
                   edgecolors="white", linewidths=1.5, zorder=3)
    ax.set_yticks(range(len(names)), [f"{n.replace('=', ' = ')}  ({shares[n] * 100:.0f}%)" for n in names])
    style(ax, "Filtered search: recall@5 against an exact scan",
          "recall@5 (k = 5, ef_search 20, mean of 2 runs)", "filter (share of passages it admits)")
    ax.set_xlim(0, 1.04)
    ax.legend(frameon=False, ncols=3, loc="upper left", bbox_to_anchor=(-0.35, -0.12), fontsize=9)
    return save(fig, "filters.png")


def save(fig: Figure, name: str) -> str:
    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, name)
    fig.tight_layout()
    # fixed metadata so re-running on unchanged CSVs gives identical files
    fig.savefig(path, dpi=150, facecolor="white", metadata={"Software": None})
    plt.close(fig)
    return path


def main() -> None:
    for draw in (ef_sweep, m_sweep, atlas, filters):
        print("wrote", draw())


if __name__ == "__main__":
    main()
