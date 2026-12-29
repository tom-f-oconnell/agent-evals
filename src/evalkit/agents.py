"""Run an agent on one task and get a ``RunRecord`` back.

Fixed interface (see ``docs/design.md``)::

    agents.run(agent, prompt, workdir, *, model, effort, max_usd, timeout_s, spend=False, **options) -> RunRecord

There are two agents.

``ClaudeCodeAgent`` builds the headless Claude Code command (``claude -p``). It costs money, so it
only runs when the caller passes ``spend=True`` and a dollar cap. Without ``spend`` the call is a
dry run: it prints the command and an estimate, starts nothing, and returns a record marked
``extra["dry_run"]`` that ``records.write`` refuses to save.

``StubAgent`` makes no model call. It picks one of a few named outcomes at set rates and runs the
matching action in the work folder. Tests and dry runs of a whole evaluation use it.

A ``Ledger`` keeps a running total of what was spent in a file, so that many runs share one cap.

This module does not sandbox anything. Pass ``ClaudeCodeAgent(wrap=...)`` to put the command
inside a container or a network namespace (see ``evalkit.sandbox``).

Only the standard library is used.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
import random
import shlex
import signal
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Iterator, Mapping, TextIO

from . import limits, pricing, records
from .records import RunRecord

try:
    import fcntl as _fcntl
except ImportError:  # pragma: no cover
    _fcntl = None

EFFORTS = ("low", "medium", "high", "xhigh", "max")  #: what `claude --effort` takes

#: Options of :func:`run` that say which run this is. They go straight into the record.
IDENTITY_OPTIONS = ("eval", "task_id", "setup", "repeat")


class SpendRefused(RuntimeError):
    """A paid run was asked for but the spend gate or the ledger did not allow it."""


# --------------------------------------------------------------------------- ledger


class Ledger:
    """A running total of money spent, kept in a file, with a cap.

    The file is JSON Lines and is only ever appended to. Before a paid run, ``reserve`` sets
    aside the most the run can cost and refuses if that would pass the cap. After the run,
    ``settle`` replaces the reserved amount with what was really spent. A run that died between
    the two keeps its reservation, which counts as spent until someone settles or releases it.

    The cap is given each time the ledger is opened, so it can be raised between sessions. The
    history in the file stays.
    """

    def __init__(self, path: str | os.PathLike, cap_usd: float):
        if isinstance(cap_usd, bool) or not isinstance(cap_usd, (int, float)) or not cap_usd > 0:
            raise SpendRefused(f"the ledger needs a dollar cap above 0, got {cap_usd!r}")
        self.path = os.fspath(path)
        self.cap_usd = float(cap_usd)

    # reading

    def entries(self) -> list[dict]:
        if not os.path.exists(self.path):
            return []
        out = []
        with open(self.path, encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    out.append(json.loads(line))
        return out

    def _state(self, entries: list[dict] | None = None) -> tuple[float, dict[str, float]]:
        spent, open_ = 0.0, {}
        for e in self.entries() if entries is None else entries:
            if e["what"] == "reserve":
                open_[e["id"]] = float(e["usd"])
            elif e["what"] == "settle":
                open_.pop(e["id"], None)
                spent += float(e["usd"])
            elif e["what"] == "release":
                open_.pop(e["id"], None)
        return spent, open_

    def spent(self) -> float:
        """Dollars settled so far."""
        return self._state()[0]

    def reserved(self) -> dict[str, float]:
        """Runs that were reserved and not settled yet, with the amount held for each."""
        return self._state()[1]

    def left(self) -> float:
        """Dollars still free under the cap: cap minus spent minus reserved."""
        spent, open_ = self._state()
        return self.cap_usd - spent - sum(open_.values())

    # writing

    @contextlib.contextmanager
    def _locked(self) -> Iterator[int]:
        folder = os.path.dirname(self.path)
        if folder:
            os.makedirs(folder, exist_ok=True)
        fd = os.open(self.path, os.O_RDWR | os.O_APPEND | os.O_CREAT, 0o644)
        try:
            if _fcntl is not None:
                _fcntl.flock(fd, _fcntl.LOCK_EX)
            yield fd
        finally:
            os.close(fd)

    def _append(self, fd: int, what: str, run_id: str, usd: float, note: str = "") -> None:
        entry = {"at": records.utc_now(), "what": what, "id": run_id, "usd": round(float(usd), 6)}
        if note:
            entry["note"] = note
        os.write(fd, (json.dumps(entry) + "\n").encode("utf-8"))

    def reserve(self, run_id: str, usd: float, note: str = "") -> None:
        """Hold ``usd`` for a run. Raises ``SpendRefused`` if the cap does not cover it."""
        if isinstance(usd, bool) or not isinstance(usd, (int, float)) or not usd > 0:
            raise SpendRefused(f"a reservation needs an amount above 0, got {usd!r}")
        with self._locked() as fd:
            spent, open_ = self._state()
            if run_id in open_:
                raise SpendRefused(f"{run_id} is already reserved in {self.path}; settle or release it first")
            left = self.cap_usd - spent - sum(open_.values())
            if usd > left + 1e-9:
                held = f", ${sum(open_.values()):.2f} is held for runs that were not settled" if open_ else ""
                raise SpendRefused(
                    f"{run_id} could cost up to ${usd:.2f}, and only ${max(left, 0):.2f} of the "
                    f"${self.cap_usd:.2f} cap is left (${spent:.2f} is spent{held}). Nothing was started."
                )
            self._append(fd, "reserve", run_id, usd, note)

    def settle(self, run_id: str, usd: float, note: str = "") -> None:
        """Record what a run really cost and drop its reservation."""
        if isinstance(usd, bool) or not isinstance(usd, (int, float)) or usd < 0:
            raise ValueError(f"a settled amount must be 0 or more, got {usd!r}")
        with self._locked() as fd:
            self._append(fd, "settle", run_id, usd, note)

    def release(self, run_id: str, note: str = "") -> None:
        """Drop a reservation for a run that never started."""
        with self._locked() as fd:
            self._append(fd, "release", run_id, 0.0, note)

    def summary(self) -> str:
        spent, open_ = self._state()
        text = f"${spent:.2f} spent of a ${self.cap_usd:.2f} cap"
        if open_:
            text += f", ${sum(open_.values()):.2f} held for {len(open_)} run(s) not settled"
        return text + f", ${max(self.cap_usd - spent - sum(open_.values()), 0):.2f} left"


def require_spend(spend: bool, max_usd: Any, what: str = "this run") -> float:
    """The spend gate. Returns the cap as a float, or raises ``SpendRefused``."""
    if not spend:
        raise SpendRefused(f"{what} would call a paid model. Pass --spend with --max-usd to allow it.")
    if isinstance(max_usd, bool) or not isinstance(max_usd, (int, float)) or not max_usd > 0:
        raise SpendRefused(f"{what} needs a dollar cap above 0 (--max-usd), got {max_usd!r}")
    return float(max_usd)


# --------------------------------------------------------------------------- Claude Code


@dataclass
class ClaudeCodeAgent:
    """The headless Claude Code command.

    The prompt is given on standard input. Output is ``stream-json``, one JSON object per line,
    which is saved as the transcript and read by :func:`read_claude_transcript`.

    ``permission_mode`` is left out by default, so Claude Code asks before it edits or runs
    anything, and in headless mode an unanswered question means no. Inside a sandbox, pass
    ``permission_mode="bypassPermissions"``.

    ``bare`` passes ``--bare``: no hooks, no memory, no keychain, no CLAUDE.md lookup, and the
    API key is the only sign-in. It keeps the host's own Claude setup out of the run.
    """

    binary: str = "claude"
    bare: bool = True
    max_turns: int | None = None
    permission_mode: str | None = None
    allowed_tools: tuple[str, ...] = ()
    disallowed_tools: tuple[str, ...] = ("WebSearch", "WebFetch")
    append_system_prompt: str | None = None
    extra_args: tuple[str, ...] = ()
    env: dict = field(default_factory=dict)  #: added to the environment of the process
    #: wrap(command, workdir, env) -> command. Use it to run inside a sandbox.
    wrap: Callable[[list[str], str, dict], list[str]] | None = None

    name = "claude-code"
    paid = True

    def command(self, *, model: str, effort: str | None, max_usd: float | None) -> list[str]:
        """The command line, without any sandbox wrapper."""
        if effort is not None and effort not in EFFORTS:
            raise ValueError(f"effort must be one of {EFFORTS} or None, got {effort!r}")
        cmd = [self.binary, "--print", "--output-format", "stream-json", "--verbose", "--model", model]
        if self.bare:
            cmd.append("--bare")
        if effort:
            cmd += ["--effort", effort]
        if max_usd is not None:
            cmd += ["--max-budget-usd", f"{float(max_usd):g}"]
        if self.max_turns is not None:
            cmd += ["--max-turns", str(int(self.max_turns))]
        if self.permission_mode:
            cmd += ["--permission-mode", self.permission_mode]
        if self.allowed_tools:
            cmd += ["--allowedTools", ",".join(self.allowed_tools)]
        if self.disallowed_tools:
            cmd += ["--disallowedTools", ",".join(self.disallowed_tools)]
        if self.append_system_prompt:
            cmd += ["--append-system-prompt", self.append_system_prompt]
        cmd += list(self.extra_args)
        return cmd

    def version(self) -> str | None:
        """What ``claude --version`` prints, or None if the program is not there. No model call."""
        try:
            out = subprocess.run([self.binary, "--version"], capture_output=True, text=True, timeout=30)
        except (OSError, subprocess.SubprocessError):
            return None
        first = (out.stdout or "").strip().split()
        return first[0] if out.returncode == 0 and first else None


@dataclass
class Transcript:
    """What a Claude Code ``stream-json`` transcript says about a run."""

    found_result: bool = False  #: the final "result" line was there
    subtype: str | None = None  #: success, error_max_turns, error_max_budget_usd, error_during_execution, ...
    is_error: bool = False
    status: str = "error"  #: mapped to a RunRecord status
    refusal: str | None = None  #: the category a safety filter named when it stopped the model
    stop: str | None = None  #: more detail for a status that is not ok
    tokens: dict = field(default_factory=records.token_counts)  #: all models together
    model_usage: dict = field(default_factory=dict)  #: {model id: tokens}
    requests: list = field(default_factory=list)  #: [(model id, tokens)] for each request seen
    usage_source: str = "none"  #: "result" (the final totals) or "messages" (added up from the stream)
    cost_reported_usd: float | None = None  #: Claude Code's own estimate
    agent_version: str | None = None
    session_id: str | None = None
    num_turns: int | None = None
    duration_ms: float | None = None
    final_text: str = ""  #: the last text the agent wrote
    ended_with_question: bool = False
    tool_uses: dict = field(default_factory=dict)  #: {tool name: count}
    last_tool: str | None = None
    denials: int = 0  #: tool calls that were refused permission
    bad_lines: int = 0  #: lines that were not JSON objects
    limit: limits.LimitState = field(default_factory=limits.LimitState)  #: the plan's usage limits, as this run saw them


_EDIT_TOOLS = ("Edit", "Write", "MultiEdit", "NotebookEdit")


def _model_usage_tokens(usage: Mapping) -> dict:
    """One entry of the result line's ``modelUsage`` as a ``tokens`` dict.

    ``cacheCreationEphemeral1hInputTokens``, where there is one, becomes ``cache_write_1h``: those
    writes cost more, and all of them have the one-hour lifetime in sessions on a Claude plan.
    """
    out = {
        "input": int(usage.get("inputTokens") or 0),
        "cache_write": int(usage.get("cacheCreationInputTokens") or 0),
        "cache_read": int(usage.get("cacheReadInputTokens") or 0),
        "output": int(usage.get("outputTokens") or 0),
    }
    one_hour = int(usage.get("cacheCreationEphemeral1hInputTokens") or 0)
    if one_hour:
        out["cache_write_1h"] = min(one_hour, out["cache_write"])
    return records.normalize_tokens(out)


def _ends_with_question(text: str) -> bool:
    text = text.strip().rstrip("*_`)\"' \n")
    return text.endswith("?")


def read_claude_transcript(path: str | os.PathLike) -> Transcript:
    """Read a Claude Code ``stream-json`` transcript (also Harbor's ``agent/claude-code.txt``).

    Token totals come from the final ``result`` line when there is one, because it also counts
    calls that never show as messages. If the run was cut off before that line, the usage of the
    messages seen so far is added up, which can undercount output a little.
    """
    t = Transcript()
    by_message: dict[str, tuple[str, dict]] = {}
    order: list[str] = []
    result: dict | None = None
    with open(path, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                event = json.loads(line)
            except ValueError:
                t.bad_lines += 1
                continue
            if not isinstance(event, dict):
                t.bad_lines += 1
                continue
            kind = event.get("type")
            if kind == "system" and event.get("subtype") == "init":
                t.agent_version = event.get("claude_code_version") or t.agent_version
                t.session_id = event.get("session_id") or t.session_id
            elif kind == "system" and event.get("api_refusal_category"):
                t.refusal = str(event["api_refusal_category"])
            elif kind == "assistant":
                message = event.get("message") or {}
                if event.get("parent_tool_use_id"):
                    continue  # a sub-agent's turn: its usage is in the result totals, its text is not the answer
                for block in message.get("content") or []:
                    if not isinstance(block, dict):
                        continue
                    if block.get("type") == "text" and (block.get("text") or "").strip():
                        t.final_text = block["text"]
                    elif block.get("type") == "tool_use":
                        name = block.get("name") or "?"
                        t.tool_uses[name] = t.tool_uses.get(name, 0) + 1
                        t.last_tool = name
                usage = message.get("usage")
                if isinstance(usage, dict) and message.get("model") != "<synthetic>":  # written by the program, not a model
                    mid = message.get("id") or f"line-{len(order)}"
                    tokens = records.tokens_from_usage(usage)
                    if mid not in by_message:
                        order.append(mid)
                        by_message[mid] = (message.get("model") or "", tokens)
                    else:  # the same response is repeated once per content block: keep the largest counts
                        model, old = by_message[mid]
                        keys = set(old) | set(tokens)
                        by_message[mid] = (model, {k: max(old.get(k, 0), tokens.get(k, 0)) for k in keys})
            elif kind == "result":
                result = event  # running totals: the last one counts
    t.requests = [by_message[mid] for mid in order]

    if result is not None:
        t.found_result = True
        t.subtype = result.get("subtype")
        t.is_error = bool(result.get("is_error"))
        t.num_turns = result.get("num_turns")
        t.duration_ms = result.get("duration_ms")
        t.session_id = result.get("session_id") or t.session_id
        cost = result.get("total_cost_usd")
        if isinstance(cost, (int, float)) and not isinstance(cost, bool):
            t.cost_reported_usd = float(cost)
        denials = result.get("permission_denials")
        t.denials = len(denials) if isinstance(denials, list) else 0
        if isinstance(result.get("result"), str) and result["result"].strip():
            t.final_text = result["result"]
        models = result.get("modelUsage")
        if isinstance(models, dict) and models:
            t.model_usage = {m: _model_usage_tokens(u) for m, u in models.items() if isinstance(u, dict)}
            t.usage_source = "result"
        elif isinstance(result.get("usage"), dict):
            model = t.requests[-1][0] if t.requests else ""
            t.model_usage = {model: records.tokens_from_usage(result["usage"])}
            t.usage_source = "result"
    if t.usage_source == "none" and t.requests:
        for model, tokens in t.requests:
            t.model_usage[model] = records.add_tokens(t.model_usage.get(model), tokens)
        t.usage_source = "messages"
    t.tokens = records.add_tokens(*t.model_usage.values()) if t.model_usage else records.token_counts()

    t.ended_with_question = _ends_with_question(t.final_text)
    t.limit = limits.read(path)
    if t.limit.hit:  # the plan's usage limit ended the run, which says nothing about the model
        t.status, t.stop = "limited", t.limit.kind or "usage limit"
    elif not t.found_result:
        t.status, t.stop = "error", "no result line"
    elif t.subtype == "success" and not t.is_error:
        edited = any(t.tool_uses.get(name) for name in _EDIT_TOOLS)
        asked = t.last_tool == "AskUserQuestion" or (t.ended_with_question and not edited)
        t.status, t.stop = ("asked", "question") if asked else ("ok", None)
    elif t.subtype == "error_max_turns":
        t.status, t.stop = "timeout", "max_turns"
    elif t.subtype == "error_max_budget_usd":
        t.status, t.stop = "budget", "max_budget_usd"
    elif result.get("stop_reason") == "refusal":
        t.status, t.stop = "refused", f"safety filter ({t.refusal or 'no category given'})"
    else:
        t.status, t.stop = "error", (t.subtype if t.subtype and t.subtype != "success" else "the result line says error")
    return t


def transcript_cost_usd(t: Transcript, on: Any = None) -> tuple[float | None, list[str]]:
    """Recompute the cost of a transcript from its tokens.

    Returns the cost and the models that have no price. The cost is None when no model could be
    priced. Each model is priced on its own totals. A request whose own prompt is over a model's
    long-prompt limit is charged the extra for that request. The stream's messages leave out most of
    the output, so for a model with such a limit this comes out too low, and Claude Code's own
    figure (``cost_reported_usd``) is the one to use.
    """
    total, priced, unpriced = 0.0, False, []
    for model, tokens in t.model_usage.items():
        try:
            total += pricing.cost_usd(model, tokens, on=on)
            priced = True
        except pricing.UnknownModel:
            unpriced.append(model)
    for model, tokens in t.requests:
        try:
            row = pricing.price(model, on)
        except pricing.UnknownModel:
            continue
        if row.long_prompt_over is not None and pricing.prompt_tokens(tokens) > row.long_prompt_over:
            total += (row.long_prompt_factor - 1) * pricing.cost_usd(model, tokens, on=on)
    return (total if priced else None), unpriced


# --------------------------------------------------------------------------- stub


@dataclass
class StubAgent:
    """An agent that calls no model.

    ``outcomes`` maps a name to a weight, for example ``{"fix": 0.6, "nothing": 0.3, "wrong": 0.1}``.
    ``actions`` maps a name to a function that is called with the work folder. A name with no
    action does nothing. The choice depends only on the seed, the model name, the task and the
    repeat, so a run gives the same result every time and does not depend on the order of runs.

    The token counts are made up. ``price_as`` prices them like a real model so that cost columns
    in a report have something in them. Records from the stub are marked ``extra["stub"]``.
    """

    outcomes: dict = field(default_factory=lambda: {"nothing": 1.0})
    actions: dict = field(default_factory=dict)
    seed: int = 0
    price_as: str | None = None
    tokens: dict = field(default_factory=lambda: {"input": 2_000, "cache_write": 20_000, "cache_read": 200_000, "output": 4_000})
    wall_s: tuple = (20.0, 240.0)  #: the made-up run time is drawn from this range

    name = "stub"
    paid = False

    def __post_init__(self) -> None:
        if not self.outcomes or any(w < 0 for w in self.outcomes.values()) or not sum(self.outcomes.values()) > 0:
            raise ValueError(f"outcomes needs weights of 0 or more with a sum above 0, got {self.outcomes!r}")
        unknown = set(self.actions) - set(self.outcomes)
        if unknown:
            raise ValueError(f"actions for outcomes that do not exist: {sorted(unknown)}")

    def _rng(self, *key: Any) -> random.Random:
        digest = hashlib.sha256(repr((self.seed,) + key).encode("utf-8")).hexdigest()
        return random.Random(int(digest[:16], 16))

    def pick(self, model: str, task_id: str, repeat: int) -> str:
        """Which outcome this run gets."""
        names = sorted(self.outcomes)
        return self._rng(model, task_id, repeat).choices(names, weights=[self.outcomes[n] for n in names])[0]

    def made_up_usage(self, model: str, task_id: str, repeat: int) -> tuple[dict, float]:
        """Token counts and a run time for this run, the same every time."""
        rng = self._rng("usage", model, task_id, repeat)
        scale = rng.uniform(0.5, 1.8)
        tokens = {k: int(v * scale) for k, v in records.normalize_tokens(self.tokens).items()}
        return tokens, round(rng.uniform(*self.wall_s), 1)


# --------------------------------------------------------------------------- run


def _identity(options: dict) -> dict:
    missing = [name for name in ("eval", "task_id") if not options.get(name)]
    if missing:
        raise TypeError(
            f"agents.run needs {' and '.join(missing)} to name the run, for example "
            "agents.run(agent, prompt, workdir, model=..., effort=..., max_usd=..., timeout_s=..., "
            "eval='bugfix', task_id='bm-001', repeat=0)"
        )
    return {
        "eval": options["eval"],
        "task_id": options["task_id"],
        "setup": options.get("setup") or "",
        "repeat": options.get("repeat") or 0,
    }


def _record_model(model: str) -> str:
    """The model name to store: the price table's id when it knows the model, else the name as given."""
    try:
        name = pricing.canonical(model)
        return name if name != "stub" else model
    except pricing.UnknownModel:
        return model


def run_id(ident: Mapping, model: str, effort: str | None) -> str:
    """A readable id for one run, used in the ledger."""
    parts = [ident["eval"], ident["task_id"], model, ident.get("setup") or "-", effort or "-", f"r{ident.get('repeat', 0)}"]
    return "/".join(str(p) for p in parts)


def run(agent: Any, prompt: str, workdir: str | os.PathLike, *, model: str, effort: str | None,
        max_usd: float | None, timeout_s: float | None, spend: bool = False, **options: Any) -> RunRecord:
    """Run ``agent`` once on ``prompt`` in ``workdir`` and return the record of that run.

    The record has no reward yet. The caller scores the work folder and sets ``reward`` and
    ``scores`` before it writes the record.

    Options:

    ``eval``, ``task_id``
        Needed. Which evaluation and which task this is.
    ``setup``, ``repeat``
        Which variant and which repeat. Default ``""`` and ``0``.
    ``transcript``
        File to save the agent's output stream in. Not saved if left out.
    ``ledger``
        A :class:`Ledger`. The run is refused if ``max_usd`` does not fit under its cap.
    ``expect_tokens``
        A ``tokens`` dict with a guess of the usage. A dry run prints what it would cost.
    ``extra``
        A dict to start the record's ``extra`` from.
    ``out``
        Where a dry run prints. Default is standard output.

    A paid agent runs only with ``spend=True`` and ``max_usd`` above 0. Otherwise this is a dry
    run: nothing starts and the record is marked ``extra["dry_run"]``.
    """
    unknown = set(options) - set(IDENTITY_OPTIONS) - {"transcript", "ledger", "expect_tokens", "extra", "out"}
    if unknown:
        raise TypeError(f"agents.run got options it does not know: {sorted(unknown)}")
    ident = _identity(options)
    workdir = os.fspath(workdir)
    extra = dict(options.get("extra") or {})
    if isinstance(agent, StubAgent) or not getattr(agent, "paid", True):
        return _run_stub(agent, workdir, model, effort, ident, extra, options.get("transcript"))
    if not spend:
        return _dry_run(agent, workdir, model, effort, max_usd, ident, extra, options)
    cap = require_spend(spend, max_usd, what=run_id(ident, model, effort))
    return _run_claude(agent, prompt, workdir, model, effort, cap, timeout_s, ident, extra, options)


def _dry_run(agent: Any, workdir: str, model: str, effort: str | None, max_usd: Any, ident: dict,
             extra: dict, options: dict) -> RunRecord:
    out: TextIO = options.get("out") or sys.stdout
    cmd = agent.command(model=model, effort=effort, max_usd=max_usd if isinstance(max_usd, (int, float)) else None)
    estimate = None
    if options.get("expect_tokens"):
        try:
            estimate = pricing.cost_usd(model, options["expect_tokens"])
        except pricing.UnknownModel:
            estimate = None
    cap = f"${float(max_usd):.2f}" if isinstance(max_usd, (int, float)) and not isinstance(max_usd, bool) else "not set"
    guess = f"about ${estimate:.2f} from the expected token counts" if estimate is not None else "no estimate given"
    print(f"DRY RUN, nothing started: {run_id(ident, model, effort)}", file=out)
    print(f"  in:       {workdir}", file=out)
    print(f"  command:  {shlex.join(cmd)}  (the prompt goes to standard input)", file=out)
    if getattr(agent, "wrap", None) is not None:
        print("            The sandbox wrapper goes around this command and is not shown.", file=out)
    print(f"  cap:      {cap} for this run. Cost: {guess}.", file=out)
    print("  To run it, pass --spend and --max-usd.", file=out)
    extra.update({"dry_run": True, "command": cmd, "estimate_usd": estimate})
    return RunRecord(model=_record_model(model), effort=effort, status="ok", reward=None, agent_version=None,
                     cost_usd=None, extra=extra, **ident)


def _write_stub_transcript(path: str, model: str, outcome: str, tokens: dict, wall_s: float) -> None:
    """A tiny transcript in Claude Code's format, so code that reads transcripts can be tested."""
    usage = {
        "input_tokens": tokens["input"], "output_tokens": tokens["output"],
        "cache_creation_input_tokens": tokens["cache_write"], "cache_read_input_tokens": tokens["cache_read"],
    }
    lines = [
        {"type": "system", "subtype": "init", "model": model, "claude_code_version": "stub", "session_id": "stub"},
        {"type": "assistant", "message": {"id": "msg_stub_1", "model": model, "role": "assistant", "usage": usage,
                                          "content": [{"type": "text", "text": f"Stub agent. Outcome: {outcome}."}]}},
        {"type": "result", "subtype": "success", "is_error": False, "num_turns": 1, "duration_ms": int(wall_s * 1000),
         "result": f"Stub agent. Outcome: {outcome}.", "session_id": "stub", "total_cost_usd": 0.0,
         "modelUsage": {model: {"inputTokens": tokens["input"], "outputTokens": tokens["output"],
                                "cacheReadInputTokens": tokens["cache_read"],
                                "cacheCreationInputTokens": tokens["cache_write"], "costUSD": 0.0}}},
    ]
    folder = os.path.dirname(path)
    if folder:
        os.makedirs(folder, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        for line in lines:
            fh.write(json.dumps(line) + "\n")


def _run_stub(agent: StubAgent, workdir: str, model: str, effort: str | None, ident: dict, extra: dict,
              transcript: Any) -> RunRecord:
    started = records.utc_now()
    outcome = agent.pick(model, ident["task_id"], ident["repeat"])
    tokens, wall_s = agent.made_up_usage(model, ident["task_id"], ident["repeat"])
    status = "ok"
    action = agent.actions.get(outcome)
    if action is not None:
        try:
            action(workdir)
        except Exception as err:  # the stub's action failed: say so in the record, do not hide it
            status = "error"
            extra["stub_error"] = f"{type(err).__name__}: {err}"
    cost = pricing.cost_usd(agent.price_as, tokens) if agent.price_as else 0.0
    extra.update({"stub": True, "stub_outcome": outcome})
    if agent.price_as:
        extra["stub_priced_as"] = pricing.canonical(agent.price_as)
    path = None
    if transcript:
        path = os.fspath(transcript)
        _write_stub_transcript(path, model, outcome, tokens, wall_s)
    return RunRecord(model=model, effort=effort, status=status, reward=None, tokens=tokens, cost_usd=cost,
                     cost_reported_usd=0.0, wall_s=wall_s, agent_version="stub", started_at=started,
                     transcript=path, extra=extra, **ident)


def _kill_group(proc: subprocess.Popen) -> None:
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(proc.pid, sig)
        except (ProcessLookupError, PermissionError):
            return
        try:
            proc.wait(timeout=10)
            return
        except subprocess.TimeoutExpired:
            continue


def _run_claude(agent: Any, prompt: str, workdir: str, model: str, effort: str | None, cap: float,
                timeout_s: float | None, ident: dict, extra: dict, options: dict) -> RunRecord:
    ledger: Ledger | None = options.get("ledger")
    rid = run_id(ident, model, effort)
    cmd = agent.command(model=model, effort=effort, max_usd=cap)
    env = dict(os.environ)
    env.setdefault("CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC", "1")
    env.update(agent.env)
    if agent.wrap is not None:
        cmd = agent.wrap(cmd, workdir, env)
    keep = options.get("transcript")
    if keep:
        path = os.fspath(keep)
        if os.path.dirname(path):
            os.makedirs(os.path.dirname(path), exist_ok=True)
    else:
        fd, path = tempfile.mkstemp(prefix="evalkit-transcript-", suffix=".jsonl")
        os.close(fd)

    if ledger is not None:
        ledger.reserve(rid, cap)  # raises SpendRefused before anything starts
    started, t0 = records.utc_now(), time.monotonic()
    timed_out, returncode, stderr_tail = False, None, ""
    try:
        with open(path, "wb") as out, tempfile.TemporaryFile() as err:
            try:
                proc = subprocess.Popen(cmd, cwd=workdir, env=env, stdin=subprocess.PIPE, stdout=out, stderr=err,
                                        start_new_session=True)
            except OSError as problem:
                # The program did not start, so nothing was spent.
                if ledger is not None:
                    ledger.release(rid, note=f"did not start: {problem}")
                extra.update({"command": cmd, "stop": "did not start", "error": f"{type(problem).__name__}: {problem}"})
                return RunRecord(model=_record_model(model), effort=effort, status="error", reward=None, cost_usd=0.0,
                                 wall_s=round(time.monotonic() - t0, 1), started_at=started, extra=extra, **ident)
            try:
                proc.communicate(prompt.encode("utf-8"), timeout=timeout_s)
            except subprocess.TimeoutExpired:
                timed_out = True
                _kill_group(proc)
            returncode = proc.returncode
            err.seek(0)
            stderr_tail = err.read()[-2000:].decode("utf-8", errors="replace")
        wall_s = round(time.monotonic() - t0, 1)
        t = read_claude_transcript(path)
        cost, unpriced = transcript_cost_usd(t, on=started)
        status, stop = t.status, t.stop
        if timed_out:
            status, stop = "timeout", "wall_clock"
        elif not t.found_result:
            status, stop = "error", f"exit code {returncode}, no result line"
        extra.update({
            "stop": stop, "exit_code": returncode, "num_turns": t.num_turns, "usage_source": t.usage_source,
            "model_usage": t.model_usage, "tool_uses": t.tool_uses, "denials": t.denials,
            "ended_with_question": t.ended_with_question, "session_id": t.session_id,
        })
        if t.limit.hit or t.limit.used:
            extra["plan_limit"] = t.limit.to_dict()
        if unpriced:
            extra["unpriced_models"] = unpriced
        if status != "ok" and stderr_tail.strip():
            extra["stderr_tail"] = stderr_tail
        if ledger is not None:
            known = [c for c in (cost, t.cost_reported_usd) if c is not None]
            # With no usage at all we cannot tell what was spent, so the whole cap stays counted.
            ledger.settle(rid, max(known) if known else cap, note="" if known else "usage unknown, cap counted")
        return RunRecord(model=_record_model(model), effort=effort, status=status, reward=None, tokens=t.tokens,
                         cost_usd=cost, cost_reported_usd=t.cost_reported_usd, wall_s=wall_s,
                         agent_version=t.agent_version, started_at=started, transcript=path if keep else None,
                         extra=extra, **ident)
    finally:
        if not keep and os.path.exists(path):
            os.unlink(path)
