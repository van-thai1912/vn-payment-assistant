import pytest

from eval.stats import calibration_table, misses, paired_bootstrap, recommend_threshold


def test_bootstrap_of_identical_configs_is_zero():
    values = [1.0, 0.5, 0.0, 1.0, 0.0]
    result = paired_bootstrap(values, values)
    assert result["diff"] == 0.0 and result["ci95"] == [0.0, 0.0]
    assert result["n"] == 5 and result["resamples"] == 2000


def test_bootstrap_of_a_constant_shift_is_that_shift():
    a = [0.9, 0.6, 0.3, 0.8]
    b = [x - 0.25 for x in a]
    result = paired_bootstrap(a, b)
    assert result["diff"] == pytest.approx(0.25)
    assert result["ci95"] == [pytest.approx(0.25), pytest.approx(0.25)]


def test_bootstrap_is_paired_reproducible_and_brackets_the_mean():
    a = [1, 1, 1, 0, 1, 0, 1, 1, 0, 1]
    b = [1, 0, 1, 0, 0, 0, 1, 0, 0, 1]
    first, again = paired_bootstrap(a, b, seed=7), paired_bootstrap(a, b, seed=7)
    assert first == again
    assert first["diff"] == pytest.approx(0.3)
    low, high = first["ci95"]
    assert 0.0 <= low <= 0.3 <= high <= 0.7  # differences are 0 or 1 here
    with pytest.raises(ValueError):
        paired_bootstrap([1, 0], [1])


def test_calibration_counts_and_recommendation():
    in_scope = [0.004, 0.08, 0.3, 0.9, 0.95]
    out_of_scope = [0.001, 0.009, 0.06]
    table = calibration_table(in_scope, out_of_scope, thresholds=(0.002, 0.01, 0.07, 0.1))
    assert [(r["in_scope_refused"], r["out_of_scope_accepted"]) for r in table] == [
        (0, 2),  # 0.002: refuses nothing in scope, accepts 0.009 and 0.06
        (1, 1),  # 0.01: refuses 0.004, accepts 0.06
        (1, 0),  # 0.07: refuses 0.004, accepts none
        (2, 0),  # 0.1: refuses 0.004 and 0.08
    ]
    assert recommend_threshold(table)["threshold"] == 0.07
    tie = calibration_table([0.5], [0.1], thresholds=(0.2, 0.3))
    assert recommend_threshold(tie)["threshold"] == 0.2  # ties go to the lower threshold


def test_misses_list_gold_units_outside_the_top_k_with_the_chunks_above():
    top = [{"chunk_id": f"c{i}", "score": 1.0} for i in range(1, 11)]
    records = [
        {"id": "a", "gold_ranks": [1, None], "gold_ranks_full": [1, 7], "top": top},
        {"id": "b", "gold_ranks": [None], "gold_ranks_full": [None], "top": top},
        {"id": "c", "gold_ranks": [2], "top": top},
    ]
    assert misses(records, k=5) == [
        {"id": "a", "gold_index": 1, "rank": 7, "above": ["c1", "c2", "c3", "c4", "c5", "c6"]},
        {"id": "b", "gold_index": 0, "rank": None, "above": [h["chunk_id"] for h in top]},
    ]
