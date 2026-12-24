"""Tables for a report, as Markdown, made from run records alone.

Fixed interface (see ``docs/design.md``)::

    report.model_table(records) -> str
    report.comparisons(records, pairs) -> str

Both take the same ``value`` and ``by`` as ``evalkit.stats``: ``value`` is what is compared
(``"reward"`` by default) and ``by`` is what a row is (``"model"`` by default, or ``"setup"``, or
``("model", "setup")``). More tables for the same records:

- :func:`mcnemar_table`: paired exact tests for right-or-wrong outcomes with one run each
- :func:`ratio_table`: cost, tokens or time of A as a multiple of B's
- :func:`rerun_table`: how much scores move between runs of the same tasks
- :func:`rate_table`: counts with Wilson intervals
- :func:`table`: any rows as a Markdown table

A report refuses records that hold the same run twice, because every number after that would
count it double. Every function returns text and prints nothing.
"""
from __future__ import annotations

import math
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from evalkit import stats
from evalkit.stats import By, Value

KEY_FIELDS = ("eval", "task_id", "model", "setup", "effort", "repeat")
DASH = "n/a"


# ---------------------------------------------------------------------------------------------
# Formatting
# ---------------------------------------------------------------------------------------------

def table(headers: Sequence[str], rows: Iterable[Sequence[Any]], align: Optional[str] = None) -> str:
    """A Markdown table. ``align`` has one letter per column: ``l`` for left, ``r`` for right.

    By default the first column is left-aligned and the others are right-aligned. A ``|`` inside
    a cell is escaped, and a line break inside a cell becomes a space.
    """
    headers = list(headers)
    align = align or "l" + "r" * (len(headers) - 1)
    if len(align) != len(headers):
        raise ValueError("align needs one letter per column")
    lines = [_line(headers), "|" + "|".join("---:" if a == "r" else "---" for a in align) + "|"]
    for row in rows:
        row = list(row)
        if len(row) != len(headers):
            raise ValueError(f"a row has {len(row)} cells, the table has {len(headers)} columns: {row!r}")
        lines.append(_line(row))
    return "\n".join(lines)


def _line(cells: Sequence[Any]) -> str:
    return "| " + " | ".join(str(c).replace("|", "\\|").replace("\n", " ") for c in cells) + " |"


def num(x: Optional[float], digits: int = 3) -> str:
    """A number with a fixed count of decimals, or ``n/a`` for None and NaN."""
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return DASH
    return f"{x:.{digits}f}"


def interval(low: Optional[float], high: Optional[float], digits: int = 3) -> str:
    """``low to high``. The word "to" is used so that a negative end is not misread."""
    if low is None or high is None or math.isnan(low) or math.isnan(high):
        return DASH
    return f"{low:.{digits}f} to {high:.{digits}f}"


def pvalue(p: Optional[float]) -> str:
    """A p-value to three decimals (four under 0.001), never printed as 0."""
    if p is None or math.isnan(p):
        return DASH
    if p < 0.0001:
        return "<0.0001"
    return f"{p:.4f}" if p < 0.001 else f"{p:.3f}"


def usd(x: Optional[float]) -> str:
    if x is None or math.isnan(x):
        return DASH
    return f"${x:,.2f}" if x >= 1 else f"${x:.3f}"


def label(arm: Any) -> str:
    """How an arm is printed: a tuple such as (model, setup) becomes ``model, setup``."""
    if isinstance(arm, tuple):
        return ", ".join("(none)" if x in ("", None) else str(x) for x in arm)
    return "(none)" if arm in ("", None) else str(arm)


def _percent(level: float) -> str:
    return f"{100 * level:g}%"


# ---------------------------------------------------------------------------------------------
# Checks
# ---------------------------------------------------------------------------------------------

def duplicates(records: Iterable[Any]) -> List[tuple]:
    """Run keys (eval, task_id, model, setup, effort, repeat) that occur more than once."""
    seen: Dict[tuple, int] = {}
    for rec in records:
        key = tuple(None if stats._get(rec, name) is stats._MISSING else stats._get(rec, name) for name in KEY_FIELDS)
        seen[key] = seen.get(key, 0) + 1
    return [key for key, count in seen.items() if count > 1]


def _checked(records: Iterable[Any]) -> List[Any]:
    records = list(records)
    twice = duplicates(records)
    if twice:
        shown = "; ".join(str(k) for k in twice[:3])
        raise ValueError(f"{len(twice)} run(s) are in the records more than once, for example {shown}. "
                         "Remove the copies before making a report.")
    return records


def _arms(records: Sequence[Any], by: By, order: Optional[Sequence[Any]]) -> List[Any]:
    found = list(dict.fromkeys(stats.arm_of(rec, by) for rec in records))
    if order is None:
        return found
    return [arm for arm in order if arm in found] + [arm for arm in found if arm not in order]


# ---------------------------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------------------------

def model_table(records: Iterable[Any], value: Value = "reward", by: By = "model", n: int = 10000, seed: int = 0,
                digits: int = 3, level: float = 0.95, order: Optional[Sequence[Any]] = None) -> str:
    """One row per model: its score with an interval, what went wrong, and what it cost.

    Columns:

    - ``tasks`` and ``runs``: tasks with a scored run, and scored runs. Runs without a score are
      listed under ``not scored``.
    - ``mean``: the mean over tasks of each task's mean over runs, with a bootstrap interval that
      redraws tasks and runs.
    - ``not ok``: runs that ended in a timeout, at the spend cap, in an error or with a question.
    - ``mixed``: tasks whose repeated runs did not all score the same.
    - ``USD``: the cost of all runs. ``per point``: dollars, thousands of tokens and minutes
      spent per point of score, which for pass or fail tasks is per solved task.
    """
    records = _checked(records)
    spread = stats.rerun_spread(records, value, by)
    rows = []
    for arm in _arms(records, by, order):
        mine = [rec for rec in records if stats.arm_of(rec, by) == arm]
        scored = [rec for rec in mine if stats.value_of(rec, value) is not None]
        if scored:
            mean, low, high = stats.bootstrap_mean(mine, arm, value, n, seed, by, level)
            s = spread[arm]
            mixed = f"{s['mixed']} of {s['tasks_repeated']}" if s["tasks_repeated"] else DASH
            tasks = s["tasks"]
        else:
            mean = low = high = None
            mixed, tasks = DASH, 0
        bad: Dict[str, int] = {}
        for rec in mine:
            status = stats._get(rec, "status")
            if status not in ("ok", stats._MISSING, None):
                bad[status] = bad.get(status, 0) + 1
        points = math.fsum(stats.value_of(rec, value) for rec in scored)
        cost = _total(mine, "cost_usd")
        tokens = _total(mine, lambda rec: _all_tokens(rec))
        seconds = _total(mine, "wall_s")

        def per_point(total: Optional[float], scale: float = 1.0) -> Optional[float]:
            return None if total is None or points <= 0 else total / scale / points

        rows.append([
            label(arm), tasks, len(scored), len(mine) - len(scored) or 0, num(mean, digits), interval(low, high, digits),
            ", ".join(f"{count} {status}" for status, count in sorted(bad.items())) or "0", mixed, usd(cost),
            usd(per_point(cost)), num(per_point(tokens, 1000.0), 1), num(per_point(seconds, 60.0), 1)])
    headers = [label(by) if not callable(by) else "arm", "tasks", "runs", "not scored", f"mean {_name(value)}",
               f"{_percent(level)} interval", "not ok", "mixed", "USD", "USD per point", "k tokens per point",
               "minutes per point"]
    return table(headers, rows)


def comparisons(records: Iterable[Any], pairs: Sequence[Tuple[Any, Any]], value: Value = "reward", by: By = "model",
                n: int = 10000, seed: int = 0, digits: int = 3, level: float = 0.95, notes: bool = True) -> str:
    """One row per pair (A, B): A minus B on the tasks both ran, paired by task.

    The interval is a bootstrap over tasks and runs. ``p`` is a two-sided sign-flip test, and
    ``p (Holm)`` corrects it for the number of pairs in this table, so list only the comparisons
    that were planned. With ``notes`` a line under the table says how the numbers were made.
    """
    records = _checked(records)
    found = [stats.paired_diff(records, a, b, value, n, seed, by, level) for a, b in pairs]
    adjusted = stats.holm([None if math.isnan(f["p"]) else f["p"] for f in found])
    rows = []
    for (a, b), f, adj in zip(pairs, found, adjusted):
        rows.append([label(a), label(b), f["n_tasks"], num(f["mean_a"], digits), num(f["mean_b"], digits),
                     num(f["diff"], digits), interval(f["low"], f["high"], digits),
                     f"{f['a_higher']} / {f['b_higher']} / {f['ties']}", pvalue(f["p"]), pvalue(adj)])
    out = table(["A", "B", "tasks", "mean A", "mean B", "A minus B", f"{_percent(level)} interval",
                 "A higher / B higher / ties", "p", "p (Holm)"], rows, align="ll" + "r" * 8)
    if notes:
        out += (f"\n\nPaired by task, on {_name(value)}. The interval is a bootstrap that redraws tasks and runs "
                f"({n} times). p is a two-sided sign-flip test, exact up to {stats.EXACT_FLIP_TASKS} tasks that differ. "
                f"Holm's correction covers the {len(rows)} comparison{'s' if len(rows) != 1 else ''} in this table.")
    return out


def mcnemar_table(records: Iterable[Any], pairs: Sequence[Tuple[Any, Any]], value: Value = "reward", by: By = "model",
                  notes: bool = True) -> str:
    """One row per pair (A, B) for a right-or-wrong outcome with one run per task: how many tasks
    only A got right, how many only B, and the exact McNemar p-value with Holm's correction."""
    records = _checked(records)
    found = [stats.mcnemar(records, a, b, value, by) for a, b in pairs]
    adjusted = stats.holm([f["p"] if f["n_tasks"] else None for f in found])
    rows = [[label(a), label(b), f["n_tasks"], f["both"], f["only_a"], f["only_b"], f["neither"],
             pvalue(f["p"]) if f["n_tasks"] else DASH, pvalue(adj)]
            for (a, b), f, adj in zip(pairs, found, adjusted)]
    out = table(["A", "B", "tasks", "both right", "only A", "only B", "neither", "p", "p (Holm)"], rows,
                align="ll" + "r" * 7)
    if notes:
        out += (f"\n\nPaired by task, on {_name(value)}. p is the exact two-sided McNemar test on the tasks that only "
                f"one side got right. Holm's correction covers the {len(rows)} comparison{'s' if len(rows) != 1 else ''} "
                "in this table.")
    return out


def ratio_table(records: Iterable[Any], pairs: Sequence[Tuple[Any, Any]], value: Value = "cost_usd", by: By = "model",
                n: int = 10000, seed: int = 0, level: float = 0.95, notes: bool = True) -> str:
    """One row per pair (A, B): A's cost, tokens or time as a multiple of B's, paired by task."""
    records = _checked(records)
    found = [stats.paired_ratio(records, a, b, value, n, seed, by, level) for a, b in pairs]
    adjusted = stats.holm([None if math.isnan(f["p"]) else f["p"] for f in found])
    rows = [[label(a), label(b), f["n_tasks"], f["dropped"], num(f["ratio"], 2), interval(f["low"], f["high"], 2),
             pvalue(f["p"]), pvalue(adj)] for (a, b), f, adj in zip(pairs, found, adjusted)]
    out = table(["A", "B", "tasks", "left out", "A / B", f"{_percent(level)} interval", "p", "p (Holm)"], rows,
                align="ll" + "r" * 6)
    if notes:
        out += (f"\n\nPaired by task, on {_name(value)}. A / B is the geometric mean of the per-task ratios, so 0.80 "
                "means A used 20 percent less. Tasks where either side is zero are left out. p is a two-sided "
                "sign-flip test on the log ratios.")
    return out


def rerun_table(records: Iterable[Any], value: Value = "reward", by: By = "model", digits: int = 2,
                order: Optional[Sequence[Any]] = None) -> str:
    """One row per model: how much its score moves between runs of the same tasks."""
    records = _checked(records)
    spread = stats.rerun_spread(records, value, by)
    rows = []
    for arm in _arms(records, by, order):
        s = spread.get(arm)
        if s is None:
            continue
        rows.append([label(arm), s["tasks_repeated"], s["repeats"],
                     ", ".join(f"{t:g}" for t in s["run_totals"]) + f" (of {s['tasks_complete']})",
                     f"{s['mixed']} of {s['tasks_repeated']}" if s["tasks_repeated"] else DASH,
                     num(s["flip_rate"], digits), num(s["sd_within"], digits)])
    return table([label(by) if not callable(by) else "arm", "tasks run more than once", "most runs",
                  "total of each run", "tasks with mixed runs", "chance two runs differ", "SD within a task"], rows)


def rate_table(counts: Sequence[Tuple[Any, int, int]], what: str = "right", level: float = 0.95, digits: int = 2) -> str:
    """Rows of (label, k, n) as counts, rates and Wilson intervals."""
    rows = []
    for name, k, total in counts:
        low, high = stats.wilson(k, total, level)
        rows.append([label(name), f"{k} of {total}", num(k / total if total else None, digits),
                     interval(low, high, digits) if total else DASH])
    return table(["", what, "rate", f"{_percent(level)} Wilson interval"], rows)


# ---------------------------------------------------------------------------------------------

def _name(value: Value) -> str:
    return getattr(value, "__name__", "value") if callable(value) else str(value)


def _total(records: Sequence[Any], value: Value) -> Optional[float]:
    found = [x for x in (stats.value_of(rec, value) for rec in records) if x is not None]
    return math.fsum(found) if found else None


def _all_tokens(rec: Any) -> Optional[float]:
    tokens = stats._get(rec, "tokens")
    if not isinstance(tokens, dict):
        return None
    return float(sum(tokens.get(k, 0) or 0 for k in ("input", "cache_write", "cache_read", "output")))
