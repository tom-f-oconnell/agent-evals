"""One evaluation run as one JSON line.

A :class:`RunRecord` describes a single run of one task by one model. Records
are appended to JSON Lines files with :func:`write` and are never edited
afterwards. Reports are built only from what :func:`read` returns.

Fixed interface (see ``docs/design.md``)::

    records.write(path, rec)
    records.read(paths) -> list[RunRecord]

Only the standard library is used.
"""
from __future__ import annotations

import dataclasses
import glob as _glob
import json
import math
import os
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Iterable

try:  # file locking is only there on POSIX; appends are still one write() call without it
    import fcntl as _fcntl
except ImportError:  # pragma: no cover
    _fcntl = None

EVALS = ("bugfix", "replay", "search")

#: ok      the run ended by itself (whatever it scored)
#: timeout it hit the wall-clock limit or the turn limit
#: budget  it hit the spend cap
#: error   the agent or the harness failed
#: asked   the agent stopped to ask a question that nobody was there to answer
#: limited the usage limit of a Claude plan cut it short, so it has to be run again and gets no reward
#: refused a safety filter of the service stopped the model on this task. That is how the model answers it, so the run
#:         counts, and a report should give these runs a line of their own
STATUSES = ("ok", "timeout", "budget", "error", "asked", "limited", "refused")

#: Every record has these four token counts. ``input`` is input that was not
#: read from or written to the cache, ``cache_write`` is all input written to
#: the cache, ``cache_read`` is input read from the cache.
TOKEN_KEYS = ("input", "cache_write", "cache_read", "output")

#: Optional counts. ``cache_write_1h`` is the part of ``cache_write`` that was
#: written with the one-hour lifetime, which is billed at a higher rate.
OPTIONAL_TOKEN_KEYS = ("cache_write_1h",)

#: The fields that say which run this is. Two records with the same key are
#: the same run written twice.
KEY_FIELDS = ("eval", "task_id", "model", "setup", "effort", "repeat")


def utc_now() -> str:
    """The current time as an ISO 8601 string in UTC, to the second."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def token_counts(input: int = 0, cache_write: int = 0, cache_read: int = 0, output: int = 0, **optional: int) -> dict:
    """Build a ``tokens`` dict. Unknown names are an error."""
    return normalize_tokens(dict(input=input, cache_write=cache_write, cache_read=cache_read, output=output, **optional))


def normalize_tokens(tokens: dict | None) -> dict:
    """Return a ``tokens`` dict with the four fixed keys as non-negative ints.

    Missing keys become 0. Optional keys are kept when present. Any other key
    is an error, so a typo does not silently lose a count.
    """
    tokens = dict(tokens or {})
    out = {}
    for key in TOKEN_KEYS:
        out[key] = _count(tokens.pop(key, 0), key)
    for key in OPTIONAL_TOKEN_KEYS:
        if key in tokens:
            out[key] = _count(tokens.pop(key), key)
    if tokens:
        raise ValueError(
            f"unknown token keys {sorted(tokens)}; the keys are {TOKEN_KEYS + OPTIONAL_TOKEN_KEYS}. "
            "Put anything else in `extra`."
        )
    if out.get("cache_write_1h", 0) > out["cache_write"]:
        raise ValueError("tokens['cache_write_1h'] is part of tokens['cache_write'] and cannot be larger")
    return out


def tokens_from_usage(usage: dict | None) -> dict:
    """Turn a ``usage`` object from the Anthropic API or Claude Code into a ``tokens`` dict.

    It reads ``input_tokens``, ``cache_creation_input_tokens``, ``cache_read_input_tokens`` and
    ``output_tokens``. If the usage splits cache writes by lifetime (``cache_creation`` with
    ``ephemeral_1h_input_tokens``), the one-hour part is kept as ``cache_write_1h``.
    """
    usage = usage or {}
    out = {
        "input": usage.get("input_tokens") or 0,
        "cache_write": usage.get("cache_creation_input_tokens") or 0,
        "cache_read": usage.get("cache_read_input_tokens") or 0,
        "output": usage.get("output_tokens") or 0,
    }
    split = usage.get("cache_creation")
    if isinstance(split, dict):
        one_hour = split.get("ephemeral_1h_input_tokens") or 0
        five_min = split.get("ephemeral_5m_input_tokens") or 0
        if not out["cache_write"]:
            out["cache_write"] = one_hour + five_min
        if one_hour:
            out["cache_write_1h"] = min(one_hour, out["cache_write"])
    return normalize_tokens(out)


def add_tokens(*dicts: dict | None) -> dict:
    """Add several ``tokens`` dicts key by key."""
    total = {key: 0 for key in TOKEN_KEYS}
    for d in dicts:
        for key, value in normalize_tokens(d).items():
            total[key] = total.get(key, 0) + value
    return total


def _count(value: Any, name: str) -> int:
    if isinstance(value, bool) or value is None:
        raise ValueError(f"tokens[{name!r}] must be a whole number, got {value!r}")
    if isinstance(value, float):
        if not value.is_integer():
            raise ValueError(f"tokens[{name!r}] must be a whole number, got {value!r}")
        value = int(value)
    if not isinstance(value, int) or value < 0:
        raise ValueError(f"tokens[{name!r}] must be a whole number of 0 or more, got {value!r}")
    return value


def _money(value: Any, name: str) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be None or a number of 0 or more, got {value!r}")
    return float(value)


@dataclass
class RunRecord:
    """One run of one task by one model.

    Only ``eval``, ``task_id`` and ``model`` have no default. Fields are checked when the record is
    made, so a bad value fails where it is written and not later in a report.
    """

    eval: str  #: "bugfix", "replay" or "search"
    task_id: str
    model: str
    setup: str = ""  #: a named variant of the same eval, for example "keyword" or "vector"
    effort: str | None = None  #: reasoning effort passed to the agent, or None for the model's default
    repeat: int = 0  #: 0 for the first run of this task, model and setup, 1 for the second, ...
    status: str = "ok"  #: one of STATUSES
    reward: float | None = None  #: from 0 to 1, or None when the run could not be scored
    scores: dict = field(default_factory=dict)  #: named part scores
    tokens: dict = field(default_factory=token_counts)  #: see TOKEN_KEYS
    cost_usd: float | None = None  #: recomputed from `tokens` with evalkit.pricing
    cost_reported_usd: float | None = None  #: what the agent itself reported
    wall_s: float | None = None  #: seconds from start to end of the run
    agent_version: str | None = None
    started_at: str = field(default_factory=utc_now)  #: ISO 8601, UTC
    transcript: str | None = None  #: path of the saved transcript, or None
    extra: dict = field(default_factory=dict)  #: anything else, JSON only

    def __post_init__(self) -> None:
        if self.eval not in EVALS:
            raise ValueError(f"eval must be one of {EVALS}, got {self.eval!r}")
        for name in ("task_id", "model"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value:
                raise ValueError(f"{name} must be a non-empty string, got {value!r}")
        if self.setup is None:
            self.setup = ""
        if not isinstance(self.setup, str):
            raise ValueError(f"setup must be a string, got {self.setup!r}")
        if self.effort is not None and not isinstance(self.effort, str):
            raise ValueError(f"effort must be a string or None, got {self.effort!r}")
        if isinstance(self.repeat, bool) or not isinstance(self.repeat, int) or self.repeat < 0:
            raise ValueError(f"repeat must be a whole number from 0, got {self.repeat!r}")
        if self.status not in STATUSES:
            raise ValueError(f"status must be one of {STATUSES}, got {self.status!r}")
        if self.reward is not None:
            if isinstance(self.reward, bool):
                self.reward = float(self.reward)
            if not isinstance(self.reward, (int, float)) or not math.isfinite(self.reward) or not 0 <= self.reward <= 1:
                raise ValueError(f"reward must be None or a number from 0 to 1, got {self.reward!r}")
            self.reward = float(self.reward)
        if not isinstance(self.scores, dict):
            raise ValueError("scores must be a dict")
        self.tokens = normalize_tokens(self.tokens)
        self.cost_usd = _money(self.cost_usd, "cost_usd")
        self.cost_reported_usd = _money(self.cost_reported_usd, "cost_reported_usd")
        self.wall_s = _money(self.wall_s, "wall_s")
        if isinstance(self.started_at, datetime):
            when = self.started_at if self.started_at.tzinfo else self.started_at.replace(tzinfo=timezone.utc)
            self.started_at = when.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        if not isinstance(self.started_at, str) or not self.started_at:
            raise ValueError(f"started_at must be an ISO 8601 string in UTC, got {self.started_at!r}")
        if self.transcript is not None:
            self.transcript = os.fspath(self.transcript)
        if not isinstance(self.extra, dict):
            raise ValueError("extra must be a dict")

    def key(self) -> tuple:
        """What identifies this run: (eval, task_id, model, setup, effort, repeat)."""
        return tuple(getattr(self, name) for name in KEY_FIELDS)

    def to_dict(self) -> dict:
        """A plain dict with the fields in their fixed order."""
        return dataclasses.asdict(self)

    def to_json(self) -> str:
        """One line of JSON, with no line break inside it."""
        return json.dumps(self.to_dict(), ensure_ascii=False, allow_nan=False, separators=(", ", ": "))

    @classmethod
    def from_dict(cls, data: dict) -> "RunRecord":
        """Build a record from a dict.

        Missing fields take their defaults, so old lines stay readable when a field is added.
        Keys that are not fields are kept in ``extra`` and not dropped.
        """
        data = dict(data)
        names = [f.name for f in dataclasses.fields(cls)]
        known = {name: data.pop(name) for name in names if name in data}
        if data:
            extra = dict(known.get("extra") or {})
            for name, value in data.items():
                extra.setdefault(name, value)
            known["extra"] = extra
        return cls(**known)


def write(path: str | os.PathLike, rec: "RunRecord | Iterable[RunRecord]") -> None:
    """Append one record (or several) to a JSON Lines file, one line each.

    The folder is made if needed. Each call is a single append, done under a file lock where the
    system has one, so several processes can write to the same file. Lines are never changed.
    """
    recs = [rec] if isinstance(rec, RunRecord) else list(rec)
    for r in recs:
        if not isinstance(r, RunRecord):
            raise TypeError(f"records.write takes RunRecord objects, got {type(r).__name__}")
        if r.extra.get("dry_run"):
            raise ValueError(
                f"{r.task_id} / {r.model}: this record comes from a dry run, in which no agent ran. "
                "Dry runs are not results and are not written."
            )
    if not recs:
        return
    data = "".join(r.to_json() + "\n" for r in recs).encode("utf-8")
    path = os.fspath(path)
    folder = os.path.dirname(path)
    if folder:
        os.makedirs(folder, exist_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
    try:
        if _fcntl is not None:
            _fcntl.flock(fd, _fcntl.LOCK_EX)
        # A file that was cut off in the middle of a line would join that line to ours.
        size = os.fstat(fd).st_size
        if size:
            with open(path, "rb") as fh:
                fh.seek(size - 1)
                if fh.read(1) != b"\n":
                    data = b"\n" + data
        view = memoryview(data)
        while view:
            view = view[os.write(fd, view):]
    finally:
        os.close(fd)  # closing the file also drops the lock


def _expand(paths: "str | os.PathLike | Iterable[str | os.PathLike]") -> list[str]:
    if isinstance(paths, (str, os.PathLike)):
        paths = [paths]
    files: list[str] = []
    for p in paths:
        p = os.fspath(p)
        if os.path.isdir(p):
            files.extend(sorted(_glob.glob(os.path.join(p, "**", "*.jsonl"), recursive=True)))
        elif os.path.exists(p):
            files.append(p)
        else:
            found = sorted(_glob.glob(p, recursive=True)) if _glob.has_magic(p) else []
            if not found:
                raise FileNotFoundError(f"no records file at {p}")
            files.extend(found)
    return files


def read(paths: "str | os.PathLike | Iterable[str | os.PathLike]") -> list[RunRecord]:
    """Read records from one or more JSON Lines files, in file order.

    ``paths`` is one path or several. Each can be a file, a folder (every ``*.jsonl`` under it, in
    name order) or a glob pattern. Blank lines are skipped. A line that is not a valid record is an
    error that names the file and the line.
    """
    out: list[RunRecord] = []
    for path in _expand(paths):
        with open(path, encoding="utf-8") as fh:
            for number, line in enumerate(fh, 1):
                if not line.strip():
                    continue
                try:
                    out.append(RunRecord.from_dict(json.loads(line)))
                except (ValueError, TypeError) as err:
                    raise ValueError(f"{path}, line {number}: {err}") from err
    return out


def append_new(path: str | os.PathLike, recs: Iterable[RunRecord]) -> list[RunRecord]:
    """Write only the records whose key is not in the file yet, and return those.

    This makes an import safe to run twice: the second time writes nothing.
    """
    path = os.fspath(path)
    seen = {r.key() for r in read(path)} if os.path.exists(path) else set()
    fresh = []
    for r in recs:
        if r.key() not in seen:
            seen.add(r.key())
            fresh.append(r)
    write(path, fresh)
    return fresh


def duplicates(recs: Iterable[RunRecord]) -> list[tuple]:
    """Keys that occur more than once. A report should refuse to run on these."""
    seen: dict[tuple, int] = {}
    for r in recs:
        seen[r.key()] = seen.get(r.key(), 0) + 1
    return [key for key, count in seen.items() if count > 1]
