"""Work through a list of runs on a Claude plan, and stop, wait or go around when a usage limit is hit.

A plan has limits on what it can use in five hours and in a week, and some models have a weekly
limit of their own. This scheduler takes runs in a fixed order, a few at a time, and

- puts a run that a limit cut short back in line, so that it never counts as a result,
- waits when a limit on every model is hit, until it lifts,
- goes on with the other models when only one model's limit is hit,
- tries a run again when the harness failed, a set number of times,
- stops starting runs at a set time, or when a set share of the week's usage is gone,
- stops at once if a run was billed to paid usage credits.

It knows nothing about how a run is made. The caller passes ``work(unit)``, which makes one run
and returns an :class:`Outcome`. What is finished is the caller's to remember: pass only the runs
that are still to do, in the order in which they should go. :func:`interleave` gives an order
in which any first part of the list is balanced over models and tasks.
"""
from __future__ import annotations

import random
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Sequence

from .limits import LimitState, when

#: How long to wait when a limit does not say when it lifts.
UNKNOWN_RESET_S = 15 * 60
#: Added to a reset time, so that the first request after it is not a second too early.
RESET_MARGIN_S = 60


@dataclass(frozen=True)
class Unit:
    """One run to make: what it is called, and which model makes it. ``data`` is the caller's."""

    name: str
    model: str
    data: Any = None


@dataclass
class Outcome:
    """How a run ended, for the scheduler."""

    kind: str  #: "done", "limited" or "error"
    limit: LimitState = field(default_factory=LimitState)
    note: str = ""

    def __post_init__(self) -> None:
        if self.kind not in ("done", "limited", "error"):
            raise ValueError(f"kind must be done, limited or error, got {self.kind!r}")


@dataclass
class Summary:
    """What a pass over the queue did."""

    done: list = field(default_factory=list)
    failed: list = field(default_factory=list)  #: (name, last note) of runs that kept failing
    left: list = field(default_factory=list)  #: names of runs that were not finished
    limited: int = 0  #: how often a limit cut a run short
    waited_s: float = 0.0
    stopped: str = ""  #: why it stopped before the end, or ""


class Clock:
    """The real time. Tests pass one that does not wait."""

    def time(self) -> float:
        return time.time()

    def wait(self, condition: threading.Condition, seconds: float) -> None:
        condition.wait(seconds)


def interleave(models: Sequence[str], tasks: Sequence[str], repeats: "int | dict", seed: int = 0) -> list[tuple[str, str, int]]:
    """(model, task, repeat) in an order where any first part is balanced.

    Repeat by repeat, and inside a repeat task by task in a shuffled order, each task with every
    model before the next task starts. The order of the models turns by one from task to task, so
    that no model always goes first. The shuffle depends only on ``seed`` and the repeat.
    """
    per_model = repeats if isinstance(repeats, dict) else {m: repeats for m in models}
    out = []
    for repeat in range(max((per_model.get(m, 0) for m in models), default=0)):
        order = list(tasks)
        random.Random(f"{seed}/{repeat}").shuffle(order)
        for i, task in enumerate(order):
            shift = i % len(models)
            for model in list(models[shift:]) + list(models[:shift]):
                if repeat < per_model.get(model, 0):
                    out.append((model, task, repeat))
    return out


class _Scheduler:
    def __init__(self, units: Iterable[Unit], work: Callable[[Unit], Outcome], *, workers: int, retries: int,
                 stop_at: "float | None", stop_share: "float | None", max_wait_s: float, clock: Any,
                 say: Callable[[str], None]):
        self.todo = list(units)
        self.work, self.workers, self.retries = work, max(1, int(workers)), retries
        self.stop_at, self.stop_share, self.max_wait_s = stop_at, stop_share, max_wait_s
        self.clock, self.say = clock, say
        self.cond = threading.Condition()
        self.active = 0
        self.order = {u.name: i for i, u in enumerate(self.todo)}
        self.tries: dict[str, int] = {}
        self.all_blocked: float = 0.0
        self.blocked: dict[str, float] = {}
        self.summary = Summary()
        self.fatal: "BaseException | None" = None

    # all of these are called with the lock held

    def _stop(self, why: str) -> None:
        if not self.summary.stopped:
            self.summary.stopped = why
            self.say(f"Stopping: {why}")
        self.cond.notify_all()

    def _next(self) -> "Unit | float | None":
        """A run to start now, or the time to look again, or None when there is nothing more to do."""
        if self.summary.stopped or self.fatal:
            return None
        now = self.clock.time()
        if self.stop_at is not None and now >= self.stop_at:
            if self.todo:
                self._stop("the time given to stop at is here")
            return None
        if not self.todo:
            return now + 5 if self.active else None  # a run in progress may still come back into line
        free = [u for u in self.todo if self.blocked.get(u.model, 0) <= now] if self.all_blocked <= now else []
        if free:
            self.todo.remove(free[0])
            return free[0]
        opens = max(self.all_blocked, min(self.blocked.get(u.model, 0) for u in self.todo))
        if self.active == 0:
            if self.stop_at is not None and opens >= self.stop_at:
                self._stop(f"the usage limit lifts only after the time given to stop at, {when(opens)}")
                return None
            if opens - now > self.max_wait_s:
                self._stop(f"the usage limit lifts {when(opens)}, which is longer than the wait that was allowed")
                return None
        return opens

    def _took(self, unit: Unit, out: Outcome) -> None:
        now, limit = self.clock.time(), out.limit
        if limit.paid_usage:
            self._stop("a run was billed to paid usage credits. Turn those off in the account's usage settings")
        if out.kind == "done":
            self.summary.done.append(unit.name)
        elif out.kind == "limited":
            self.summary.limited += 1
            opens = (limit.resets_at + RESET_MARGIN_S) if limit.resets_at else now + UNKNOWN_RESET_S
            opens = max(opens, now + RESET_MARGIN_S)
            if limit.scope == "model":
                if opens > self.blocked.get(unit.model, 0):
                    self.blocked[unit.model] = opens
                    self.say(f"{unit.model} has reached its own usage limit. It lifts {when(opens)}. The other models go on.")
            elif opens > self.all_blocked:
                self.all_blocked = opens
                self.say(f"The plan's usage limit is reached ({limit.kind or 'unnamed'}). It lifts {when(opens)}.")
            self._back(unit)
        else:
            self.tries[unit.name] = self.tries.get(unit.name, 0) + 1
            if self.tries[unit.name] > self.retries:
                self.summary.failed.append((unit.name, out.note))
                self.say(f"{unit.name} failed {self.tries[unit.name]} times and is left out: {out.note}")
                last = self.summary.failed[-3:]
                if len(last) == 3 and not self.summary.done:
                    self._stop("the first three runs failed, so something is wrong with the setup")
            else:
                self._back(unit)
        share = limit.used.get("seven_day")
        if self.stop_share is not None and share is not None and share >= self.stop_share and self.todo:
            self._stop(f"{share:.0%} of the week's usage is gone, and the limit given was {self.stop_share:.0%}")

    def _back(self, unit: Unit) -> None:
        self.todo.append(unit)
        self.todo.sort(key=lambda u: self.order[u.name])

    def _worker(self) -> None:
        while True:
            with self.cond:
                while True:
                    got = self._next()
                    if got is None:
                        return
                    if isinstance(got, Unit):
                        self.active += 1
                        break
                    before = self.clock.time()
                    self.clock.wait(self.cond, min(max(got - before, 0.05), 60.0))
                    if self.active == 0:
                        self.summary.waited_s += max(0.0, self.clock.time() - before)
            try:
                out = self.work(got)
            except Exception as err:  # the harness broke on this run: count it as a failed try
                out = Outcome("error", note=f"{type(err).__name__}: {err}")
            except BaseException as err:
                with self.cond:
                    self.fatal = err
                    self.active -= 1
                    self._back(got)
                    self.cond.notify_all()
                return
            with self.cond:
                self.active -= 1
                self._took(got, out)
                self.cond.notify_all()

    def go(self) -> Summary:
        threads = [threading.Thread(target=self._worker, daemon=True) for _ in range(self.workers)]
        for t in threads:
            t.start()
        try:
            for t in threads:
                while t.is_alive():
                    t.join(0.5)
        except KeyboardInterrupt:
            with self.cond:
                self._stop("stopped by hand. Runs in progress are not finished")
            raise
        if self.fatal is not None:
            raise self.fatal
        self.summary.left = [u.name for u in self.todo]
        return self.summary


def run(units: Iterable[Unit], work: Callable[[Unit], Outcome], *, workers: int = 4, retries: int = 2,
        stop_at: "float | None" = None, stop_share: "float | None" = None, max_wait_s: float = 6 * 3600,
        clock: Any = None, say: Callable[[str], None] = print) -> Summary:
    """Make every run in ``units``, ``workers`` at a time. See the module's text for the rules.

    ``stop_at`` is a time in seconds since 1970 after which nothing new starts. ``stop_share`` is
    a share of the week's usage, from 0 to 1. ``max_wait_s`` is the longest wait for a limit to
    lift. When every run that is left has to wait longer than that, the queue stops.
    """
    return _Scheduler(units, work, workers=workers, retries=retries, stop_at=stop_at, stop_share=stop_share,
                      max_wait_s=max_wait_s, clock=clock or Clock(), say=say).go()
