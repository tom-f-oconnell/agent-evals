"""power.py against brute force, against simulation and against the planners' numbers."""
import math
from itertools import product

import numpy as np
import pytest

from evalkit import power as P
from evalkit import stats


def brute_force_power(n, only_a, only_b, alpha=0.05):
    """Every way n items can fall into (only A, only B, neither or both), one item at a time."""
    total = 0.0
    chance = (only_a, only_b, 1 - only_a - only_b)
    for outcome in product(range(3), repeat=n):
        b, c = outcome.count(0), outcome.count(1)
        if stats.mcnemar_exact(b, c) < alpha:
            total += math.prod(chance[x] for x in outcome)
    return total


def test_mcnemar_power_equals_brute_force_on_small_cases():
    for n, a, b in ((6, 0.5, 0.1), (8, 0.6, 0.05), (9, 0.3, 0.3)):
        assert P.mcnemar_power(n, a, b) == pytest.approx(brute_force_power(n, a, b), abs=1e-12)


def test_mcnemar_power_by_hand():
    # with 6 items the test rejects only at 6 against 0 (p = 2/64): power = only_a**6 + only_b**6
    assert P.mcnemar_power(6, 0.5, 0.1) == pytest.approx(0.5 ** 6 + 0.1 ** 6)
    # with 5 items no split rejects (5 against 0 gives 2/32 = 0.0625)
    assert P.mcnemar_power(5, 0.9, 0.0) == 0.0
    assert P.mcnemar_power(0, 0.4, 0.1) == 0.0
    assert P.mcnemar_power(30, 0.0, 0.0) == 0.0
    assert P.mcnemar_power(30, 1.0, 0.0) == pytest.approx(1.0)


def test_mcnemar_power_agrees_with_simulation():
    rng = np.random.default_rng(0)
    draws = rng.multinomial(36, [0.40, 0.07, 0.53], size=20000)
    simulated = np.mean([stats.mcnemar_exact(int(b), int(c)) < 0.05 for b, c, _ in draws])
    assert P.mcnemar_power(36, 0.40, 0.07) == pytest.approx(simulated, abs=0.01)


@pytest.mark.parametrize("n, only_a, only_b, expected", [
    (15, 0.40, 0.07, 0.31),   # the 15 paper questions of 2026-12-23
    (36, 0.40, 0.07, 0.83),   # 36 new paper questions, if that lead is real
    (51, 0.40, 0.07, 0.94),   # pooled with the 15
    (36, 0.35, 0.08, 0.65),   # 36 questions on the queue's text
    (62, 0.35, 0.08, 0.90),   # pooled with the 26
    (72, 0.15, 0.05, 0.39),   # stage 2: a gap of 10 points
])
def test_mcnemar_power_gives_the_search_plan_numbers(n, only_a, only_b, expected):
    assert P.mcnemar_power(n, only_a, only_b) == pytest.approx(expected, abs=0.006)


def test_mcnemar_false_alarm_rate_is_under_alpha():
    for n in (10, 36, 80):
        assert P.mcnemar_power(n, 0.2, 0.2) <= 0.05
        assert P.mcnemar_power(n, 0.2, 0.2, alpha=0.01) <= 0.01


def test_mcnemar_power_is_the_same_whichever_method_leads():
    assert P.mcnemar_power(40, 0.3, 0.1) == pytest.approx(P.mcnemar_power(40, 0.1, 0.3))


def test_mcnemar_items_needed():
    n = P.mcnemar_items_needed(0.40, 0.07)
    assert P.mcnemar_power(n, 0.40, 0.07) >= 0.8 > P.mcnemar_power(n - 1, 0.40, 0.07)
    assert all(P.mcnemar_power(m, 0.40, 0.07) >= 0.8 for m in range(n, n + 11))
    assert 30 <= n <= 40
    # a lead half that size needs about three times the questions
    assert 100 <= P.mcnemar_items_needed(0.27, 0.10) <= 125
    assert P.mcnemar_items_needed(0.11, 0.10, limit=50) is None


def test_ability_for_gives_the_asked_pass_rate():
    rng = np.random.default_rng(1)
    for rate, spread in ((0.83, 2.0), (0.5, 1.0), (0.93, 0.0), (0.3, 1.5)):
        a = P.ability_for(rate, spread)
        passed = 1 / (1 + np.exp(-(a - spread * rng.standard_normal(400000))))
        assert passed.mean() == pytest.approx(rate, abs=0.003)
    assert P.ability_for(0.5, 0.0) == pytest.approx(0.0, abs=1e-9)


def test_paired_power_matches_the_bugfix_plan():
    # the plan's table: 0.90 against 0.75, 25 tasks, 3 runs, spread 2: 0.68; 0.85 against 0.65, 20 tasks: 0.67
    assert P.paired_power(25, 3, 0.90, 0.75, task_sd=2.0, sims=1500)["power"] == pytest.approx(0.68, abs=0.06)
    assert P.paired_power(20, 3, 0.85, 0.65, task_sd=1.0, sims=1500)["power"] == pytest.approx(0.67, abs=0.06)


def test_paired_power_rises_with_tasks_and_with_runs():
    few = P.paired_power(15, 1, 0.9, 0.7, sims=800)["power"]
    more_tasks = P.paired_power(50, 1, 0.9, 0.7, sims=800)["power"]
    more_runs = P.paired_power(15, 5, 0.9, 0.7, sims=800)["power"]
    assert more_tasks > few + 0.2 and more_runs > few + 0.2


def test_paired_power_with_no_true_difference_is_the_false_alarm_rate():
    out = P.paired_power(25, 3, 0.85, 0.85, sims=2000, seed=3)
    assert out["power"] <= 0.07
    assert abs(out["mean_diff"]) < 0.01


def test_paired_power_reports_the_true_difference_and_is_repeatable():
    out = P.paired_power(30, 3, 0.9, 0.75, sims=1500, seed=5)
    assert out["mean_diff"] == pytest.approx(0.15, abs=0.01)
    assert out == P.paired_power(30, 3, 0.9, 0.75, sims=1500, seed=5)
    assert 0 < out["se"] < 0.02


def test_a_part_each_model_has_to_itself_lowers_power():
    shared = P.paired_power(30, 3, 0.9, 0.75, task_sd=1.5, sims=1500)["power"]
    own = P.paired_power(30, 3, 0.9, 0.75, task_sd=1.5, model_task_sd=1.5, sims=1500)["power"]
    assert own < shared


def test_ratio_power_matches_the_search_plan():
    # a 20 percent saving in tokens, 72 questions, log spread 0.5: 0.96
    assert P.ratio_power(72, 0.8, 0.5, sims=3000)["power"] == pytest.approx(0.96, abs=0.02)
    assert P.ratio_power(72, 1.0, 0.5, sims=3000)["power"] <= 0.07
    assert P.ratio_power(36, 0.8, 0.5, sims=1500)["power"] < P.ratio_power(72, 0.8, 0.5, sims=1500)["power"]


def test_rerun_noise_matches_the_bugfix_plan():
    # 30 tasks at 83 percent, spread 2: the total moves by about 1.7 tasks, and two reruns differ by 2 or more half the time
    out = P.rerun_noise(30, 0.83, task_sd=2.0)
    assert out["sd_total"] == pytest.approx(1.68, abs=0.05)
    assert out["differ_by"][2] == pytest.approx(0.51, abs=0.04)
    assert out["differ_by"][1] > out["differ_by"][2] > out["differ_by"][3] > out["differ_by"][4]


def test_rerun_noise_without_task_spread_is_binomial():
    # every task passes with chance 0.5: the total has standard deviation sqrt(20 * 0.25)
    assert P.rerun_noise(20, 0.5, task_sd=0.0)["sd_total"] == pytest.approx(math.sqrt(5))


def test_wilson_half_width():
    assert P.wilson_half_width(36, 0.7) == pytest.approx(0.145, abs=0.01)
    assert P.wilson_half_width(15, 0.5) > P.wilson_half_width(80, 0.5)


def test_command_line_tables(capsys):
    assert P.main(["mcnemar", "--n", "15", "36", "--only-a", "0.40", "--only-b", "0.07"]) == 0
    out = capsys.readouterr().out
    assert "| 15 | 0.31 |" in out and "| 36 | 0.83 |" in out
    assert P.main(["paired", "--tasks", "20", "--repeats", "1", "3", "--rates", "0.9", "0.7", "--sims", "300"]) == 0
    assert "| tasks | 1 run | 3 runs |" in capsys.readouterr().out
    assert P.main(["ratio", "--tasks", "36", "--ratio", "0.8", "--log-sd", "0.5", "--sims", "300"]) == 0
    assert P.main(["rerun", "--tasks", "30", "--rate", "0.83", "--task-sd", "2", "--sims", "300"]) == 0
    assert "SD of the total" in capsys.readouterr().out
