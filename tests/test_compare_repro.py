from scripts.compare_repro import committed_path, compare_rows


def rows(*values: float, ef: str = "20") -> list:
    return [{"run": str(i), "ef_search": ef, "recall": str(v)} for i, v in enumerate(values)]


def test_a_rerun_inside_the_committed_range_passes() -> None:
    assert compare_rows(rows(0.87, 0.95), rows(0.91)) == (1, [])


def test_a_rerun_far_outside_the_range_is_named() -> None:
    compared, outside = compare_rows(rows(0.87, 0.95), rows(0.60))
    assert compared == 1 and "ef_search=20" in outside[0]


def test_different_settings_are_not_compared_with_each_other() -> None:
    assert compare_rows(rows(0.9, ef="20"), rows(0.1, ef="40")) == (0, [])


def test_file_pairs() -> None:
    assert committed_path("results/scale_repro.csv", "repro") == "results/scale.csv"
    assert committed_path("results/repro.csv", "repro") == "results/run3.csv"
