"""Unit tests for scripts.compare_examples: no database needed."""

from scripts.compare_examples import compare, parse, same_value

PLAN = """EXPLAIN SELECT 1
--------------

+----+-------+-------+-----------+------+------------+
| id | table | type  | key       | rows | r_filtered |
+----+-------+-------+-----------+------+------------+
|  1 | c     | index | embedding | {rows} | {r_filtered} |
+----+-------+-------+-----------+------+------------+
--------------
SELECT title, dist
--------------

+-------+-------+
| title | dist  |
+-------+-------+
| {title} | {dist} |
+-------+-------+
"""


def text(rows: str = "4361", r_filtered: str = "2.98", title: str = "Value at risk",
         dist: str = "0.175", key: str = "embedding") -> str:
    return PLAN.replace("| embedding |", f"| {key} |").format(
        rows=rows, r_filtered=r_filtered, title=title, dist=dist)


def test_the_same_output_matches() -> None:
    assert compare(parse(text()), parse(text())) == ([], [])


def test_borders_and_padding_do_not_matter() -> None:
    wide = text().replace("| 4361 |", "|    4361   |").replace("+------+", "+-----------+")
    assert compare(parse(text()), parse(wide)) == ([], [])


def test_estimates_and_counts_are_only_reported() -> None:
    failures, notes = compare(parse(text()), parse(text(rows="4083", r_filtered="3.10")))
    assert failures == []
    assert len(notes) == 2 and "rows" in notes[0] and "r_filtered" in notes[1]


def test_a_different_key_fails() -> None:
    failures, _ = compare(parse(text()), parse(text(key="NULL")))
    assert len(failures) == 1 and "key" in failures[0]


def test_a_different_result_row_fails() -> None:
    failures, _ = compare(parse(text()), parse(text(title="Expected shortfall")))
    assert len(failures) == 1 and "title" in failures[0]


def test_numbers_get_a_small_tolerance_only() -> None:
    assert same_value("0.17500001", "0.175")
    assert not same_value("0.176", "0.175")
    assert not same_value("abc", "abd")


def test_a_missing_statement_fails() -> None:
    shorter = text().split("SELECT title, dist")[0]
    failures, _ = compare(parse(text()), parse(shorter))
    assert failures and "expected" in failures[0]


def test_the_header_is_not_a_row() -> None:
    rows = [item for item in parse(text()) if item[0] == "row"]
    assert len(rows) == 2
    assert rows[0][1] == ("id", "table", "type", "key", "rows", "r_filtered")


def results(*rows: str) -> str:
    return "SELECT\n--\n| title | dist |\n" + "".join(f"| {r} | 0.3 |\n" for r in rows) + "--\n"


def test_one_missed_neighbour_in_a_distance_ranked_table_is_only_reported() -> None:
    failures, notes = compare(parse(results("a", "b", "c")), parse(results("a", "c", "d")))
    assert failures == [] and notes


def test_two_missed_neighbours_fail() -> None:
    failures, _ = compare(parse(results("a", "b", "c")), parse(results("a", "d", "e")))
    assert failures
