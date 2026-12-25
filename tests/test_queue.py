import threading
from collections import Counter

import pytest

from evalkit import queue
from evalkit.limits import LimitState
from evalkit.queue import Outcome, Unit


class FakeClock:
    """Time that moves only when the queue waits."""

    def __init__(self, now=1_000_000.0):
        self.now = now

    def time(self):
        return self.now

    def wait(self, condition, seconds):
        self.now += seconds


def units(*names):
    return [Unit(n, n.split("-")[0]) for n in names]


def go(todo, work, **kw):
    clock = kw.pop("clock", None) or FakeClock()
    return queue.run(todo, work, workers=kw.pop("workers", 1), clock=clock, say=lambda s: None, **kw)


def test_everything_is_done_in_order():
    seen = []
    got = go(units("a-1", "b-1", "a-2"), lambda u: seen.append(u.name) or Outcome("done"))
    assert seen == got.done == ["a-1", "b-1", "a-2"] and not got.left and not got.stopped


def test_a_limit_on_every_model_is_waited_for_and_the_run_is_made_again():
    clock, tries, times = FakeClock(), Counter(), []

    def work(unit):
        tries[unit.name] += 1
        times.append((unit.name, clock.now))
        if unit.name == "b-1" and tries["b-1"] == 1:
            return Outcome("limited", LimitState(hit=True, kind="five_hour", resets_at=clock.now + 3600))
        return Outcome("done")

    got = go(units("a-1", "b-1", "a-2"), work, clock=clock)
    assert got.done == ["a-1", "b-1", "a-2"] and got.limited == 1
    assert times[2][0] == "b-1" and times[2][1] - times[1][1] >= 3600
    assert got.waited_s >= 3600


def test_one_models_limit_lets_the_others_go_on():
    clock, seen = FakeClock(), []

    def work(unit):
        seen.append(unit.name)
        if unit.model == "fable" and clock.now < 1_000_000 + 7200:
            return Outcome("limited", LimitState(hit=True, kind="seven_day_overage_included", resets_at=1_000_000 + 7200))
        return Outcome("done")

    got = go(units("fable-1", "opus-1", "fable-2", "opus-2"), work, clock=clock)
    assert seen == ["fable-1", "opus-1", "opus-2", "fable-1", "fable-2"]
    assert sorted(got.done) == ["fable-1", "fable-2", "opus-1", "opus-2"]


def test_a_limit_that_lifts_too_late_stops_the_queue_and_keeps_what_is_left():
    clock = FakeClock()
    got = go(units("a-1", "a-2"), lambda u: Outcome("limited", LimitState(hit=True, kind="seven_day", resets_at=clock.now + 90_000)),
             clock=clock, max_wait_s=6 * 3600)
    assert got.left == ["a-1", "a-2"] and not got.done and "longer than the wait" in got.stopped


def test_the_stop_time():
    clock = FakeClock()

    def work(unit):
        clock.now += 100
        return Outcome("done")

    got = go(units("a-1", "a-2", "a-3"), work, clock=clock, stop_at=clock.now + 150)
    assert got.done == ["a-1", "a-2"] and got.left == ["a-3"] and "time given" in got.stopped


def test_the_share_of_the_week():
    got = go(units("a-1", "a-2"), lambda u: Outcome("done", LimitState(used={"seven_day": 0.91})), stop_share=0.9)
    assert got.done == ["a-1"] and got.left == ["a-2"] and "91%" in got.stopped


def test_paid_credits_stop_it_at_once():
    got = go(units("a-1", "a-2"), lambda u: Outcome("done", LimitState(paid_usage=True)))
    assert got.done == ["a-1"] and got.left == ["a-2"] and "paid" in got.stopped


def test_a_failing_run_is_tried_again_and_then_left_out():
    tries = Counter()

    def work(unit):
        tries[unit.name] += 1
        if unit.name == "a-2":
            raise RuntimeError("docker said no")
        return Outcome("done")

    got = go(units("a-1", "a-2", "a-3"), work, retries=2)
    assert tries["a-2"] == 3 and got.failed == [("a-2", "RuntimeError: docker said no")]
    assert got.done == ["a-1", "a-3"] and not got.left


def test_when_nothing_works_it_stops_early():
    got = go(units(*[f"a-{i}" for i in range(10)]), lambda u: Outcome("error", note="x"), retries=0)
    assert len(got.failed) == 3 and len(got.left) == 7 and "setup" in got.stopped


def test_several_at_a_time():
    now, most, lock, gate = 0, 0, threading.Lock(), threading.Barrier(3, timeout=5)

    def work(unit):
        nonlocal now, most
        with lock:
            now += 1
            most = max(most, now)
        gate.wait()
        with lock:
            now -= 1
        return Outcome("done")

    got = queue.run(units(*[f"a-{i}" for i in range(9)]), work, workers=3, say=lambda s: None)
    assert most == 3 and len(got.done) == 9


def test_any_first_part_of_the_order_is_balanced():
    models, tasks = ["h", "s", "o", "f"], [f"t{i}" for i in range(25)]
    order = queue.interleave(models, tasks, 3)
    assert len(order) == len(set(order)) == 300
    for n in range(1, 301):
        per_model = Counter(m for m, _t, _r in order[:n])
        assert max(per_model.values()) - min(per_model.get(m, 0) for m in models) <= 1
    assert {t for _m, t, _r in order[:100]} == set(tasks)
    assert order == queue.interleave(models, tasks, 3)
    fewer = queue.interleave(models, tasks, {"h": 3, "s": 3, "o": 3, "f": 1})
    assert len(fewer) == 250 and sum(m == "f" for m, _t, _r in fewer) == 25


def test_outcome_kinds():
    with pytest.raises(ValueError):
        Outcome("fine")
