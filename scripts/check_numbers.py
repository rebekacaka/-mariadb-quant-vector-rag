"""List the README, findings and tutorial numbers that no results file backs, as a checklist for the final proofread.

Every number in the README must come from a results file produced by a ``make`` target. Checking
that by hand across hundreds of numbers is where mistakes slip through, so this script does the
mechanical part: it takes every decimal number and percentage in ``README.md``, ``FINDINGS.md`` and ``TUTORIAL.md``
(outside code blocks), and looks for a value in ``results/*.csv`` or ``results/examples.txt`` that rounds to it at
the same number of decimals. A percentage is also matched as a share (``8.3%`` against
``0.0829``). A number from a sum, mean, minimum or ratio of several values will not match, so the
output is a list *to check by hand*, not a list of errors: for each unmatched number, the person
proofreading finds the file and computation it comes from, or removes it.

Integers are skipped (counts such as "60 questions" are too common to match meaningfully), and so
are numbers in a small list of known constants (versions, dimensions, dates).

Reads ``README.md``, ``FINDINGS.md``, ``TUTORIAL.md`` and ``results/``; writes nothing. Exit code 0 always: this is an aid, not a gate.

Usage: .venv/bin/python -m scripts.check_numbers   (or: make check-numbers)
"""

import csv
import glob
import re
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from typing import List, Set, Tuple

DOCUMENTS = ["README.md", "FINDINGS.md", "TUTORIAL.md", "DESIGN.md", "SETUP.md"]
NUMBER = re.compile(r"(?<![\w.])(\d+\.\d+)(%?)(?![\w.])")
# known constants that are not measurements: MariaDB / tool versions, model dimension, fixed params
CONSTANTS = {"11.8", "11.8.9", "3.12", "1.0", "0.0", "1e0", "2.0", "1.1", "0.1"}


def results_values() -> Set[Decimal]:
    values: Set[Decimal] = set()
    for path in glob.glob("results/*.csv"):
        with open(path, encoding="utf-8", newline="") as f:
            for row in csv.reader(f):
                for cell in row:
                    for token in re.findall(r"-?\d+(?:\.\d+)?", cell):
                        values.add(Decimal(token))
    with open("results/examples.txt", encoding="utf-8") as f:
        for token in re.findall(r"-?\d+(?:\.\d+)?", f.read()):
            values.add(Decimal(token))
    return values


def document_numbers(path: str) -> List[Tuple[int, str, bool]]:
    """(line number, number text, is percentage) for every decimal number outside code blocks."""
    found: List[Tuple[int, str, bool]] = []
    in_code = False
    with open(path, encoding="utf-8") as f:
        for number, line in enumerate(f, start=1):
            if line.lstrip().startswith("```"):
                in_code = not in_code
                continue
            if in_code:
                continue
            for text, percent in NUMBER.findall(line):
                if text not in CONSTANTS:
                    found.append((number, text, percent == "%"))
    return found


def matches(text: str, percent: bool, values: Set[Decimal]) -> bool:
    target = Decimal(text)
    places = Decimal(1).scaleb(-len(text.split(".")[1]))
    candidates = [target]
    if percent:
        candidates.append(target / 100)
    for value in values:
        for wanted in candidates:
            step = places if wanted == target else places / 100
            try:
                if value.quantize(step, rounding=ROUND_HALF_UP) == wanted.quantize(step):
                    return True
            except InvalidOperation:
                continue
    return False


def main() -> None:
    values = results_values()
    for path in DOCUMENTS:
        numbers = document_numbers(path)
        unmatched = [(n, t, p) for n, t, p in numbers if not matches(t, p, values)]
        print(f"{len(numbers)} decimal numbers in {path}; {len(numbers) - len(unmatched)} match a "
              f"results value directly; {len(unmatched)} to check by hand:")
        for line, text, percent in unmatched:
            print(f"  {path}:{line}  {text}{'%' if percent else ''}")


if __name__ == "__main__":
    main()
