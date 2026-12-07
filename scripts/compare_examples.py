"""Compare a fresh run of the SQL tutorial with the committed output: same plans, same rows.

``make examples`` runs ``sql/examples.sql`` and writes ``results/examples.txt``: every statement,
its result rows and the plans ``EXPLAIN`` and ``ANALYZE`` show. The tutorial (TUTORIAL.md) teaches
those plans, so a reader's fresh build must give the same ones. This script is how the CI job
checks that on every push, on x86 and ARM runners, against a database built from scratch with
``make setup-sql``.

Two files are read and parsed line by line. Text lines (the echoed statements) must be equal.
Table rows are compared cell by cell; numbers within a small relative tolerance, because a
distance computed on another processor may differ in its last digits. Four plan columns are
reported but never fail the comparison:

- ``rows`` and ``filtered``: the optimizer's estimates, which come from InnoDB's sampled
  statistics and differ between builds (the Intel Mac check got 4,083 where we got 4,361);
- ``r_rows`` and ``r_filtered``: what ``ANALYZE`` counted, which depends on the shape of the
  HNSW graph, and every build is a different graph (FINDINGS.md section 4).

The table a plan reads first, its access type, key, ref and Extra must match, and so must every
result row, with one exception. A search ranked by distance goes through the approximate index, and
every build is a different graph: it can miss a true neighbour and return the next one instead (the
ARM runner did, for the fifth row of tutorial step 5). In a table with a ``dist`` or ``distance``
column and at least three rows, at most ``MISSED_ROWS`` row may differ; it is reported, and two or more fail.

Reads the two files given; writes nothing. Exit code 1 if anything that must match differs.

Usage: python -m scripts.compare_examples <committed examples.txt> <new examples.txt>
"""

import sys
from typing import List, Optional, Sequence, Set, Tuple

# plan columns that may differ between two correct builds
REPORTED_ONLY = {"rows", "filtered", "r_rows", "r_filtered"}
REL_TOLERANCE = 1e-5
ABS_TOLERANCE = 1e-6
DISTANCE_COLUMNS = {"dist", "distance"}
MISSED_ROWS = 1

# ("text", line) or ("row", header, cells): header is the table's column names
Item = Tuple[str, Tuple[str, ...], Tuple[str, ...]]


def cells(line: str) -> Tuple[str, ...]:
    """The cells of a ``| a | b |`` table line, stripped."""
    return tuple(cell.strip() for cell in line.strip().strip("|").split("|"))


def parse(text: str) -> List[Item]:
    """Every text line and table row of a mariadb ``--table --verbose`` output, in order.

    Border lines (``+---+``) are dropped: their width follows the longest value, which can change
    when an estimate does. The first ``|`` line of each table is its header.
    """
    items: List[Item] = []
    header: Optional[Tuple[str, ...]] = None
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("+") and stripped.endswith("+"):
            continue
        if stripped.startswith("|"):
            if header is None:
                header = cells(stripped)
            else:
                items.append(("row", header, cells(stripped)))
            continue
        header = None                      # any other line ends the table
        if stripped:
            items.append(("text", (), (stripped,)))
    return items


def same_value(a: str, b: str) -> bool:
    """Equal strings, or numbers equal within the tolerance."""
    if a == b:
        return True
    try:
        x, y = float(a), float(b)
    except ValueError:
        return False
    return abs(x - y) <= ABS_TOLERANCE + REL_TOLERANCE * abs(y)


def tables(items: Sequence[Item]) -> List[List[int]]:
    """The positions of the rows of each result table, in order."""
    found: List[List[int]] = []
    for i, item in enumerate(items):
        if item[0] != "row":
            continue
        if found and found[-1][-1] == i - 1 and items[i - 1][1] == item[1]:
            found[-1].append(i)
        else:
            found.append([i])
    return found


def approximate_rows(expected: Sequence[Item], actual: Sequence[Item]) -> Set[int]:
    """Positions inside distance-ranked tables that differ by no more than ``MISSED_ROWS`` rows.

    Rows are matched as a set, not by position: a missed neighbour moves every row after it up.
    """
    allowed: Set[int] = set()
    for positions in tables(expected):
        header = expected[positions[0]][1]
        # a one- or two-row result has no "last neighbour" to lose: it must match
        if len(positions) < 3 or not DISTANCE_COLUMNS & set(header) or positions[-1] >= len(actual):
            continue
        if any(actual[i][0] != "row" or actual[i][1] != header for i in positions):
            continue
        unmatched = [actual[i][2] for i in positions]
        missing = 0
        for i in positions:
            for row in unmatched:
                if all(same_value(a, b) for a, b in zip(expected[i][2], row)):
                    unmatched.remove(row)
                    break
            else:
                missing += 1
        if missing <= MISSED_ROWS:
            allowed.update(positions)
    return allowed


def compare(expected: Sequence[Item], actual: Sequence[Item]) -> Tuple[List[str], List[str]]:
    """(failures, notes): differences that must not happen, and allowed ones worth showing."""
    failures: List[str] = []
    notes: List[str] = []
    if len(expected) != len(actual):
        failures.append(f"{len(expected)} lines and rows expected, {len(actual)} found")
    approximate = approximate_rows(expected, actual)
    for number, (want, got) in enumerate(zip(expected, actual), start=1):
        kind, header, want_cells = want
        if got[0] != kind or got[1] != header or len(got[2]) != len(want_cells):
            failures.append(f"item {number}: expected {want_cells}, found {got[2]}")
            continue
        for column, a, b in zip(header or ("text",) * len(want_cells), want_cells, got[2]):
            if same_value(a, b):
                continue
            message = f"item {number}, {column}: expected {a!r}, found {b!r}"
            allowed = column in REPORTED_ONLY or number - 1 in approximate
            (notes if allowed else failures).append(message)
    return failures, notes


def main() -> None:
    if len(sys.argv) != 3:
        sys.exit("usage: python -m scripts.compare_examples <committed> <new>")
    with open(sys.argv[1], encoding="utf-8") as f:
        expected = parse(f.read())
    with open(sys.argv[2], encoding="utf-8") as f:
        actual = parse(f.read())
    failures, notes = compare(expected, actual)
    for note in notes:
        print("allowed difference (depends on the build):", note)
    for failure in failures:
        print("DIFFERENT:", failure)
    print(f"{len(expected)} lines and rows compared: {len(failures)} different, "
          f"{len(notes)} allowed differences")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
