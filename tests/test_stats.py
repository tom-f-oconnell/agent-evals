"""stats.py against cases worked by hand and against known values."""
import math

import numpy as np
import pytest

from evalkit import stats
from evalkit.records import RunRecord


def rec(model, task, reward, repeat=0, setup="", **more):
    return RunRecord(eval="bugfix", task_id=task, model=model, setup=setup, repeat=repeat, reward=reward, **more)


def runs(model, rewards_by_task, setup=""):
    """{task: [reward of run 0, run 1, ...]} as records."""
    return [rec(model, task, r, repeat=i, setup=setup) for task, rs in rewards_by_task.items() for i, r in enumerate(rs)]


# --- exact McNemar ----------------------------------------------------------------------------

@pytest.mark.parametrize("b, c, p", [
    (6, 1, 0.125),               # 2 * (C(7,0) + C(7,1)) / 2**7 = 16 / 128
    (1, 6, 0.125),               # the order of the two methods does not matter
    (2, 0, 0.5),                 # 2 * 1 / 4
    (5, 0, 0.0625),              # 2 * 1 / 32
    (8, 1, 20 / 512),            # 2 * (1 + 9) / 2**9
    (9, 2, 134 / 2048),          # 2 * (1 + 11 + 55) / 2**11
    (10, 3, 756 / 8192),         # 2 * (1 + 13 + 78 + 286) / 2**13
    (3, 3, 1.0),                 # an even split can not be more even
    (0, 0, 1.0),                 # nothing to compare
])
def test_mcnemar_exact_by_hand(b, c, p):
    assert stats.mcnemar_exact(b, c) == pytest.approx(p, abs=1e-12)


def test_mcnemar_exact_rejects_bad_counts():
    with pytest.raises(ValueError):
        stats.mcnemar_exact(-1, 2)
    with pytest.raises(ValueError):
        stats.mcnemar_exact(1.5, 2)


# --- Fisher -----------------------------------------------------------------------------------

def test_fisher_exact_known_values():
    # 25 of 30 against 28 of 30: the comparison in the brief, p = 0.42
    assert stats.fisher_exact(25, 30, 28, 30) == pytest.approx(0.4238, abs=5e-4)
    # the tea-tasting table, 3 of 4 against 1 of 4: (1 + 16 + 16 + 1) / 70
    assert stats.fisher_exact(3, 4, 1, 4) == pytest.approx(34 / 70, abs=1e-12)
    # 4 of 4 against 0 of 4: only the two extreme tables, 2 / 70
    assert stats.fisher_exact(4, 4, 0, 4) == pytest.approx(2 / 70, abs=1e-12)
    assert stats.fisher_exact(5, 10, 5, 10) == pytest.approx(1.0)
    assert stats.fisher_exact(25, 30, 28, 30) == pytest.approx(stats.fisher_exact(28, 30, 25, 30))


# --- Wilson -----------------------------------------------------------------------------------

def test_wilson_by_hand():
    z2 = 1.959963984540054 ** 2
    low, high = stats.wilson(5, 10)
    # centre 0.5, half width z * sqrt(0.025 + z^2/400) / (1 + z^2/10)
    half = 1.959963984540054 * math.sqrt(0.025 + z2 / 400) / (1 + z2 / 10)
    assert (low, high) == pytest.approx((0.5 - half, 0.5 + half), abs=1e-12)
    assert (round(low, 4), round(high, 4)) == (0.2366, 0.7634)
    # at 0 of n the interval is 0 to z^2 / (n + z^2), and at n of n it mirrors that
    assert stats.wilson(0, 10) == pytest.approx((0.0, z2 / (10 + z2)), abs=1e-12)
    assert stats.wilson(10, 10) == pytest.approx((10 / (10 + z2), 1.0), abs=1e-12)
    assert stats.wilson(0, 0) == (0.0, 1.0)


def test_wilson_width_at_36_questions_is_about_15_points():
    low, high = stats.wilson(25, 36)
    assert 0.14 < (high - low) / 2 < 0.16


def test_wilson_level():
    narrow, wide = stats.wilson(18, 26, level=0.8), stats.wilson(18, 26, level=0.99)
    assert wide[0] < narrow[0] < 18 / 26 < narrow[1] < wide[1]


# --- Holm -------------------------------------------------------------------------------------

def test_holm_by_hand():
    # sorted: 0.01, 0.03, 0.04 -> 3 * 0.01 = 0.03, 2 * 0.03 = 0.06, max(0.06, 1 * 0.04) = 0.06
    assert stats.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert stats.holm([0.5]) == [0.5]
    assert stats.holm([0.6, 0.7]) == [1.0, 1.0]
    assert stats.holm([]) == []
    # two planned tests: the smaller p is doubled, the larger keeps its value unless the first passes it
    assert stats.holm([0.125, 0.04]) == pytest.approx([0.125, 0.08])
    assert stats.holm([0.03, 0.04]) == pytest.approx([0.06, 0.06])


def test_holm_keeps_none_and_does_not_count_it():
    out = stats.holm([0.01, None, 0.04])
    assert out[1] is None and out[0] == pytest.approx(0.02) and out[2] == pytest.approx(0.04)


# --- Cohen's kappa ----------------------------------------------------------------------------

def test_cohen_kappa_by_hand():
    # table [[20, 5], [10, 15]]: agreement 35/50 = 0.7, by chance 0.5*0.6 + 0.5*0.4 = 0.5, kappa 0.4
    first = [1] * 25 + [0] * 25
    second = [1] * 20 + [0] * 5 + [1] * 10 + [0] * 15
    assert stats.cohen_kappa(first, second) == pytest.approx(0.4)
    assert stats.cohen_kappa([0, 1, 2, 2], [0, 1, 2, 2]) == pytest.approx(1.0)
    assert stats.cohen_kappa([2, 2, 2], [2, 2, 2]) == 1.0


def test_cohen_kappa_weighted_counts_near_misses_as_partly_right():
    a = [0, 0, 1, 1, 2, 2]
    near = [0, 1, 1, 2, 2, 1]   # every miss is one step
    far = [0, 2, 1, 1, 2, 0]    # the misses are two steps
    assert stats.cohen_kappa(a, near, "linear", categories=[0, 1, 2]) > stats.cohen_kappa(a, near, categories=[0, 1, 2])
    assert stats.cohen_kappa(a, far, "linear", categories=[0, 1, 2]) < stats.cohen_kappa(a, far, categories=[0, 1, 2])
    # by hand for a 2 by 2 table, where weights change nothing
    assert stats.cohen_kappa([0, 0, 1, 1], [0, 1, 1, 1], "linear") == pytest.approx(stats.cohen_kappa([0, 0, 1, 1], [0, 1, 1, 1]))


# --- values out of records --------------------------------------------------------------------

def test_value_of_fields_scores_and_paths():
    r = RunRecord(eval="search", task_id="q1", model="m", reward=1, scores={"correct": True, "ndcg": 0.5},
                  tokens={"input": 3, "output": 7}, cost_usd=0.25, extra={"turns": 4})
    assert stats.value_of(r) == 1.0
    assert stats.value_of(r, "correct") == 1.0
    assert stats.value_of(r, "scores.ndcg") == 0.5
    assert stats.value_of(r, "tokens.output") == 7.0
    assert stats.value_of(r, "cost_usd") == 0.25
    assert stats.value_of(r, "turns") == 4.0
    assert stats.value_of(r, "nothing") is None
    assert stats.value_of(r, lambda x: x.tokens["input"] + x.tokens["output"]) == 10.0
    assert stats.value_of(r.to_dict(), "tokens.output") == 7.0
    # a score may share its name with a method of the record
    assert stats.value_of(RunRecord(eval="search", task_id="q", model="m", scores={"key": 0.5}), "key") == 0.5


def test_task_means_by_hand():
    records = runs("a", {"t1": [1, 0, 1], "t2": [0]}) + runs("b", {"t1": [1]})
    records.append(rec("a", "t3", None))      # a run that could not be scored is left out
    assert stats.task_means(records) == {"a": {"t1": pytest.approx(2 / 3), "t2": 0.0}, "b": {"t1": 1.0}}
    assert stats.task_values(records)["a"]["t1"] == [1.0, 0.0, 1.0]


def test_runs_are_ordered_by_repeat_not_by_file_order():
    records = [rec("a", "t", 0.2, repeat=2), rec("a", "t", 0.0, repeat=0), rec("a", "t", 0.1, repeat=1)]
    assert stats.task_values(records)["a"]["t"] == [0.0, 0.1, 0.2]


def test_by_setup_and_by_pairs():
    records = runs("m1", {"t1": [1]}, setup="search") + runs("m1", {"t1": [0]}, setup="grep")
    assert stats.task_means(records, by="setup") == {"search": {"t1": 1.0}, "grep": {"t1": 0.0}}
    assert stats.task_means(records, by=("model", "setup")) == {("m1", "search"): {"t1": 1.0}, ("m1", "grep"): {"t1": 0.0}}
    assert stats.task_means(records, by=lambda r: r.setup.upper())["GREP"] == {"t1": 0.0}


# --- bootstrap --------------------------------------------------------------------------------

def test_bootstrap_mean_of_constant_scores_has_no_width():
    records = runs("a", {f"t{i}": [1, 1] for i in range(5)})
    assert stats.bootstrap_mean(records, "a", n=500) == (1.0, 1.0, 1.0)


def test_bootstrap_mean_matches_the_binomial_it_should_follow():
    # 20 tasks, half passed, one run each: a resampled mean is Binomial(20, 0.5) / 20.
    # P(X <= 5) = 0.021 and P(X <= 6) = 0.058, so the 2.5th percentile is 6/20, and by symmetry 14/20.
    records = runs("a", {f"t{i}": [i % 2] for i in range(20)})
    mean, low, high = stats.bootstrap_mean(records, "a", n=20000, seed=1)
    assert mean == 0.5
    assert (low, high) == pytest.approx((0.30, 0.70), abs=1e-9)


def test_bootstrap_resamples_runs_inside_a_task():
    # one task with runs 0 and 1: tasks can not vary, so all spread comes from redrawing the two runs.
    # The redrawn task mean is 0, 0.5 or 1 with chance 1/4, 1/2, 1/4: standard deviation sqrt(1/8).
    records = runs("a", {"t": [0, 1]})
    boot = stats._bootstrap([[[0.0, 1.0]]], 40000, seed=2)[0]
    assert set(np.unique(boot)) == {0.0, 0.5, 1.0}
    assert boot.std() == pytest.approx(math.sqrt(1 / 8), abs=0.01)
    assert np.mean(boot == 0.5) == pytest.approx(0.5, abs=0.02)
    mean, low, high = stats.bootstrap_mean(records, "a", n=4000)
    assert (mean, low, high) == (0.5, 0.0, 1.0)


def test_bootstrap_handles_tasks_with_different_numbers_of_runs():
    per_task = [[1.0], [0.0, 0.0, 1.0], [0.5, 0.5]]
    boot = stats._bootstrap([per_task], 30000, seed=3)[0]
    # the mean of the resampled means is the plain mean of task means: (1 + 1/3 + 0.5) / 3
    assert boot.mean() == pytest.approx((1 + 1 / 3 + 0.5) / 3, abs=0.01)
    assert boot.min() >= 0 and boot.max() <= 1


def test_bootstrap_is_the_same_for_the_same_seed():
    records = runs("a", {f"t{i}": [i % 3 == 0, i % 2 == 0] for i in range(12)})
    assert stats.bootstrap_mean(records, "a", n=2000, seed=5) == stats.bootstrap_mean(records, "a", n=2000, seed=5)
    assert stats.bootstrap_mean(records, "a", n=2000, seed=5) != stats.bootstrap_mean(records, "a", n=2000, seed=6)


def test_bootstrap_mean_unknown_model():
    with pytest.raises(ValueError):
        stats.bootstrap_mean(runs("a", {"t": [1]}), "b")


# --- sign flip --------------------------------------------------------------------------------

def test_sign_flip_by_hand():
    # differences 1, 2, 3 sum to 6; of the 8 sign patterns only +++ and --- reach 6: p = 2/8
    assert stats.sign_flip([1, 2, 3]) == 0.25
    # 1, 1, 2: sums are 4, 2, 2, 0, 0, -2, -2, -4; |sum| >= 4 twice: p = 2/8
    assert stats.sign_flip([1, 1, 2]) == 0.25
    # one difference: both signs are as far from zero: p = 1
    assert stats.sign_flip([0.3]) == 1.0
    assert stats.sign_flip([0, 0, 0]) == 1.0
    assert stats.sign_flip([]) == 1.0


def test_exact_sign_flip_is_mcnemar_on_pass_fail_outcomes():
    for b, c in ((6, 1), (8, 1), (9, 2), (2, 0), (4, 4)):
        diffs = [1] * b + [-1] * c + [0] * 7
        assert stats.sign_flip(diffs) == pytest.approx(stats.mcnemar_exact(b, c), abs=1e-12)


def test_random_sign_flip_agrees_with_the_exact_one():
    rng = np.random.default_rng(0)
    d = list(rng.normal(0.4, 1.0, size=18))
    exact = stats.sign_flip(d)
    old = stats.EXACT_FLIP_TASKS
    try:
        stats.EXACT_FLIP_TASKS = 0
        drawn = stats.sign_flip(d, n=40000, seed=1)
    finally:
        stats.EXACT_FLIP_TASKS = old
    assert drawn == pytest.approx(exact, abs=0.01)


def test_sign_flip_with_many_tasks_finds_a_clear_difference():
    d = [0.2] * 40 + [-0.2] * 5
    assert stats.sign_flip(d, n=5000) < 0.001 + 1 / 5001


# --- paired difference ------------------------------------------------------------------------

def test_paired_diff_by_hand():
    a = {"t1": [1, 1], "t2": [1, 0], "t3": [0, 0], "t4": [1, 1]}
    b = {"t1": [0, 0], "t2": [0, 0], "t3": [0, 0], "t5": [1, 1]}
    out = stats.paired_diff(runs("a", a) + runs("b", b), "a", "b", n=2000)
    # common tasks t1, t2, t3 with differences 1, 0.5, 0: mean 0.5
    assert out["n_tasks"] == 3
    assert out["diff"] == pytest.approx(0.5)
    assert (out["mean_a"], out["mean_b"]) == (pytest.approx(0.5), 0.0)
    assert (out["a_higher"], out["b_higher"], out["ties"]) == (2, 0, 1)
    # the two non-zero differences 1 and 0.5: patterns sum to 1.5, 0.5, -0.5, -1.5; two reach 1.5
    assert out["p"] == 0.5
    assert out["low"] <= out["diff"] <= out["high"]
    assert 0 <= out["low"] and out["high"] <= 1


def test_paired_diff_of_a_model_with_itself_is_zero():
    records = runs("a", {f"t{i}": [i % 2] for i in range(10)}) + runs("b", {f"t{i}": [i % 2] for i in range(10)})
    out = stats.paired_diff(records, "a", "b", n=1000)
    assert out["diff"] == 0 and out["p"] == 1.0 and out["low"] == 0 and out["high"] == 0


def test_paired_diff_swapping_models_flips_the_sign():
    a = {f"t{i}": [i % 2, 1] for i in range(15)}
    b = {f"t{i}": [0, i % 3 == 0] for i in range(15)}
    records = runs("a", a) + runs("b", b)
    ab, ba = stats.paired_diff(records, "a", "b", n=3000, seed=4), stats.paired_diff(records, "b", "a", n=3000, seed=4)
    assert ab["diff"] == pytest.approx(-ba["diff"])
    assert ab["p"] == pytest.approx(ba["p"])
    assert ab["low"] == pytest.approx(-ba["high"], abs=0.03)


def test_paired_diff_pairing_makes_the_interval_narrower_than_two_separate_ones():
    # b is a on every task but one, so the paired difference is known far better than either mean
    a = {f"t{i}": [i % 2] for i in range(40)}
    b = dict(a, t0=[1])
    out = stats.paired_diff(runs("a", a) + runs("b", b), "b", "a", n=4000)
    _, low, high = stats.bootstrap_mean(runs("a", a), "a", n=4000)
    assert out["high"] - out["low"] < (high - low) / 2


def test_paired_diff_with_nothing_in_common():
    out = stats.paired_diff(runs("a", {"t1": [1]}) + runs("b", {"t2": [1]}), "a", "b")
    assert out["n_tasks"] == 0 and math.isnan(out["diff"]) and math.isnan(out["p"])


def test_paired_diff_on_setups():
    records = runs("m", {f"q{i}": [1] for i in range(8)}, setup="search") + runs("m", {f"q{i}": [i < 2] for i in range(8)}, setup="grep")
    out = stats.paired_diff(records, "search", "grep", by="setup", n=1000)
    assert out["diff"] == pytest.approx(0.75)
    assert out["p"] == pytest.approx(stats.mcnemar_exact(6, 0))


def test_paired_ratio_by_hand():
    a = [rec("a", f"t{i}", 1, cost_usd=c) for i, c in enumerate([2.0, 4.0, 8.0])]
    b = [rec("b", f"t{i}", 1, cost_usd=c) for i, c in enumerate([1.0, 1.0, 1.0])]
    out = stats.paired_ratio(a + b, "a", "b", n=2000)
    assert out["ratio"] == pytest.approx(4.0)       # the geometric mean of 2, 4 and 8
    assert out["n_tasks"] == 3 and out["dropped"] == 0
    assert 2.0 <= out["low"] <= 4.0 <= out["high"] <= 8.0
    assert out["p"] == 0.25                          # all three logs have the same sign: 2 of 8 patterns


def test_paired_ratio_drops_tasks_that_cost_nothing():
    a = [rec("a", "t0", 1, cost_usd=0.0), rec("a", "t1", 1, cost_usd=3.0)]
    b = [rec("b", "t0", 1, cost_usd=1.0), rec("b", "t1", 1, cost_usd=1.0)]
    out = stats.paired_ratio(a + b, "a", "b", n=500)
    assert out["ratio"] == pytest.approx(3.0) and out["dropped"] == 1 and out["n_tasks"] == 1


# --- McNemar from records, and rerun spread ----------------------------------------------------

def test_mcnemar_from_records():
    words = {f"q{i}": [1] for i in range(7)}
    words.update({f"q{i}": [0] for i in range(7, 15)})
    meaning = {f"q{i}": [1] for i in range(1, 13)}
    meaning.update({f"q{i}": [0] for i in (0, 13, 14)})
    out = stats.mcnemar(runs("x", words, setup="words") + runs("x", meaning, setup="meaning"), "meaning", "words", by="setup")
    # the 12-23 papers result: meaning found 6 that words missed, words 1 that meaning missed
    assert (out["only_a"], out["only_b"], out["both"], out["neither"], out["n_tasks"]) == (6, 1, 6, 2, 15)
    assert out["p"] == 0.125


def test_mcnemar_refuses_scores_that_are_not_pass_or_fail():
    with pytest.raises(ValueError):
        stats.mcnemar(runs("a", {"t": [1, 0]}) + runs("b", {"t": [1, 1]}), "a", "b")


def test_rerun_spread_by_hand():
    a = {"t1": [1, 1, 1], "t2": [1, 0, 1], "t3": [0, 0, 0], "t4": [0, 1, 0], "t5": [1]}
    out = stats.rerun_spread(runs("a", a))["a"]
    assert (out["tasks"], out["tasks_repeated"], out["repeats"], out["tasks_complete"]) == (5, 4, 3, 4)
    assert out["run_totals"] == [2.0, 2.0, 2.0]
    assert (out["mixed"], out["mixed_share"]) == (2, 0.5)
    # t2 and t4 each have 2 of 3 run pairs that differ; t1 and t3 have none: (0 + 2/3 + 0 + 2/3) / 4
    assert out["flip_rate"] == pytest.approx(1 / 3)
    # pooled: t2 and t4 each have a sum of squares of 2/3, over 8 degrees of freedom
    assert out["sd_within"] == pytest.approx(math.sqrt((4 / 3) / 8))


def test_rerun_spread_without_repeats():
    out = stats.rerun_spread(runs("a", {"t1": [1], "t2": [0]}))["a"]
    assert out["tasks_repeated"] == 0 and math.isnan(out["mixed_share"]) and math.isnan(out["flip_rate"])
    assert out["run_totals"] == [1.0]
