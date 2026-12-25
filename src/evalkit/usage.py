"""What runs on a Claude plan used: one line per session, a table per model, and what the week is worth.

A plan sends no bill to read afterwards. So each session is written down as it ends: its tokens,
what those would cost at list prices, and the plan's own reading of its limits at that moment.
The file is JSON Lines and is only ever added to.

    usage.note(path, usage.entry("pilot-opus-q07", "claude-opus-5-6", "ok", tokens=rec.tokens,
                                 list_price_usd=rec.cost_usd, wall_s=rec.wall_s, limit=state))
    lines = usage.read(path)
    print(usage.summary(lines, left={"claude-opus-5-6": 12}))     # usage.table and usage.notes, together

A session that a usage limit cut short gets a line too, with the status "limited", because what it
used before the limit is gone all the same.

Only the standard library is used, and ``report`` for the table.
"""
from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from typing import Any, Callable, Iterable, Mapping

from . import limits, records, report

try:
    import fcntl as _fcntl
except ImportError:  # pragma: no cover
    _fcntl = None


def entry(run: str, model: str, status: str, *, tokens: "Mapping | None" = None, list_price_usd: "float | None" = None,
          wall_s: "float | None" = None, limit: "limits.LimitState | None" = None, token_was_in_files: int = 0,
          **more: Any) -> dict:
    """One line about one session. ``limit`` is what ``limits.read`` found in its transcript."""
    limit = limit or limits.LimitState()
    line = {"at": records.utc_now(), "run": run, "model": model, "status": status,
            "tokens": dict(tokens) if tokens else None, "list_price_usd": list_price_usd, "wall_s": wall_s,
            "used": dict(limit.used), "resets": dict(limit.resets), "paid_usage": bool(limit.paid_usage),
            "token_was_in_files": int(token_was_in_files)}
    line.update(more)
    return line


def note(path: "str | os.PathLike", line: Mapping) -> None:
    """Add one line to the file, in one write, so that threads and processes can share it."""
    path = os.fspath(path)
    if os.path.dirname(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
    data = (json.dumps(dict(line), ensure_ascii=False) + "\n").encode("utf-8")
    fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
    try:
        if _fcntl is not None:
            _fcntl.flock(fd, _fcntl.LOCK_EX)
        os.write(fd, data)
    finally:
        os.close(fd)


def read(path: "str | os.PathLike") -> list:
    """Every line of the file, oldest first. A file that is not there is an empty list."""
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def weekly_rate(lines: list) -> "dict | None":
    """How much of the week's usage went with how much list price, from the first to the last reading.

    The plan does not say what a percent is worth. Two readings and the tokens between them do.
    Other use of the same plan in that time counts in, so it is only as good as the plan was quiet.
    None when there are fewer than two readings. ``whole_week`` is None when the share moved by
    less than half a percent.
    """
    seen = [x for x in lines if (x.get("used") or {}).get("seven_day") is not None]
    if len(seen) < 2:
        return None
    first, last = seen[0], seen[-1]
    if ((last.get("resets") or {}).get("seven_day") or 0) - ((first.get("resets") or {}).get("seven_day") or 0) > 3600:
        # the week began again in between: count from the first reading of the new week
        seen = [x for x in seen if (x.get("resets") or {}).get("seven_day") == (last.get("resets") or {}).get("seven_day")]
        first = seen[0]
    gone = last["used"]["seven_day"] - first["used"]["seven_day"]
    start, end = lines.index(first), lines.index(last)
    price = sum(x.get("list_price_usd") or 0 for x in lines[start + 1: end + 1])
    return {"share": gone, "price": price, "used": last["used"]["seven_day"],
            "resets": (last.get("resets") or {}).get("seven_day"), "whole_week": price / gone if gone > 0.005 else None}


def table(lines: Iterable[Mapping], left: "Mapping | None" = None, *, by: "str | Callable[[Mapping], Any]" = "model",
          title: str = "model", name: Callable[[Any], str] = str) -> str:
    """Tokens and list price per model, and what the runs that are left would use at the same rate.

    ``left`` is ``{model: runs still to make}``. Without it nothing is known about what is left,
    and the table has no columns for that. ``by`` names the field to group by, or is a function
    of a line, for example one that gives "stage 2, opus". Sessions without tokens (one that
    never started) are left out. A session that a limit cut short counts with what it used.
    """
    key = by if callable(by) else (lambda x: x.get(by))
    groups: dict = {}
    for x in lines:
        if x.get("tokens"):
            groups.setdefault(key(x), []).append(x)
    for k in left or {}:
        groups.setdefault(k, [])
    rows = []
    for k, mine in groups.items():
        n_left = (left or {}).get(k, 0)
        if not mine:
            rows.append([name(k), 0, report.DASH, report.DASH, report.DASH, n_left, report.DASH])
            continue
        price = sum(x.get("list_price_usd") or 0 for x in mine)
        out = sum(x["tokens"].get("output", 0) for x in mine)
        rows.append([name(k), len(mine), report.usd(price), report.usd(price / len(mine)), f"{out / len(mine):,.0f}", n_left,
                     report.usd(n_left * price / len(mine))])
    head = [title, "runs", "list price so far", "per run", "output tokens per run", "runs left", "list price of those"]
    if left is None:
        head, rows = head[:5], [row[:5] for row in rows]
    return report.table(head, rows)


def notes(lines: list) -> list:
    """Sentences about the runs as a whole: how many a limit cut short, where the week stands, what it is worth."""
    out = []
    limited = sum(x.get("status") == "limited" for x in lines)
    if limited:
        out.append(f"{limited} run(s) were cut short by a usage limit. They are made again and never counted as failures.")
    paid = sum(bool(x.get("paid_usage")) for x in lines)
    if paid:
        out.append(f"WARNING: {paid} run(s) say they went on past the plan's limit on paid usage credits. Turn those off in "
                   "the account's usage settings.")
    last = next((x for x in reversed(lines) if (x.get("used") or {}).get("seven_day") is not None), None)
    if last is None:
        return out + ["No reading of the week's usage in the transcripts yet. Look at the usage page of your account."]
    resets = last.get("resets") or {}
    out.append(f"The week's usage stands at {last['used']['seven_day']:.0%} and resets {limits.when(resets.get('seven_day'))}."
               + (f" The five hours stand at {last['used']['five_hour']:.0%} and reset {limits.when(resets.get('five_hour'))}."
                  if last["used"].get("five_hour") is not None else ""))
    rate = weekly_rate(lines)
    if rate and rate["whole_week"]:
        out.append(f"{rate['share']:.0%} of the week went with about {report.usd(rate['price'])} at list prices, so the whole "
                   f"week is worth roughly {report.usd(rate['whole_week'])} for this mix of models. Use the plan for nothing "
                   "else while you measure this. A model can also have a weekly limit of its own that this does not show.")
    return out


def summary(lines: list, left: "Mapping | None" = None, **table_options: Any) -> str:
    """The table, then the sentences of :func:`notes`, as plain text."""
    if not lines:
        return "No runs on the plan yet."
    return "\n\n".join([table(lines, left, **table_options), "\n".join(notes(lines))])


def parse_until(text: "str | None") -> "float | None":
    """A time such as 2026-12-27T15:30Z as seconds since 1970. In UTC when no offset is given. None for no text."""
    if not text:
        return None
    try:
        when = datetime.fromisoformat(text.strip().replace("Z", "+00:00"))
    except ValueError:
        raise ValueError(f"a stop time looks like 2026-12-27T15:30Z, not {text!r}") from None
    return (when if when.tzinfo else when.replace(tzinfo=timezone.utc)).timestamp()
