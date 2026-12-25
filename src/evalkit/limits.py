"""Usage limits of a Claude plan: read them from a transcript, and keep a plan run from costing money.

A run that is signed in with a Claude plan can be cut short by the plan's usage limit. That says
nothing about the model, so such a run must never count as a failure. This module finds it.

Claude Code writes ``rate_limit_event`` lines into its ``stream-json`` output. Each one holds the
state of the plan's windows: the share used, and when each window resets. When a limit is reached
the event's status is "rejected", and the run ends with a text such as "You've hit your 5-hour
limit". Both were seen with Claude Code 2.1.358 against a stand-in for the model that answered as
the API does at a limit. No real plan has been run into its limit with this code yet.

    state = limits.read(transcript_path)
    state.hit           True when a limit ended or blocked the run
    state.scope         "all" for a limit on every model, "model" for one that covers one model
    state.resets_at     when it lifts, in seconds since 1970, or None
    state.used          {"five_hour": 0.12, "seven_day": 0.34}, the newest reading

``check_plan_environment`` says what in a shell's environment would make a plan run bill an API
account instead. ``auth_status`` asks the ``claude`` program what it is signed in with, for a
machine that is signed in the normal way and has no token variable. ``scrub`` takes a sign-in
token out of files that a run left behind.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import time
from dataclasses import dataclass, field
from typing import Iterable, Mapping

#: Limits that cover every model. Any other named limit is taken as one model's own.
SHARED_WINDOWS = ("five_hour", "seven_day")

#: The start of the text Claude Code ends a limited run with.
_LIMIT_TEXT = re.compile(r"you['\u2019]ve (?:hit|reached) your .{0,60}?limit", re.IGNORECASE)

#: Variables that make Claude Code sign in with something other than the plan. Each can cost money.
BILLING_VARIABLES = ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_BASE_URL", "CLAUDE_CODE_USE_BEDROCK",
                     "CLAUDE_CODE_USE_VERTEX", "CLAUDE_CODE_USE_FOUNDRY", "AWS_BEARER_TOKEN_BEDROCK")

#: The variable that holds a plan's token, made by ``claude setup-token``.
PLAN_TOKEN = "CLAUDE_CODE_OAUTH_TOKEN"

#: What ``claude auth status`` names as the sign-in when a plan pays: the token variable, and a
#: sign-in that is kept on the machine (``claude``, then ``/login``). Seen with Claude Code 2.1.358.
PLAN_SIGN_INS = ("oauth_token", "claude.ai")

#: What such a token looks like.
_TOKEN = re.compile(rb"sk-ant-[a-z]{2,8}[0-9]{0,3}-[A-Za-z0-9_\-]{16,}")
REMOVED = b"[sign-in token removed]"


@dataclass
class LimitState:
    """What a transcript says about the plan's limits."""

    hit: bool = False
    kind: str | None = None  #: Claude Code's name for the limit, for example "five_hour"
    resets_at: float | None = None
    paid_usage: bool = False  #: the run went on past the plan's limit on paid usage credits
    used: dict = field(default_factory=dict)  #: {window: share used, 0 to 1}
    resets: dict = field(default_factory=dict)  #: {window: when it resets}
    text: str = ""  #: the sentence the run ended with, when a limit ended it
    #: The plan was refusing requests when the transcript ends, and the run did not end well, but its end does
    #: not name a limit: it was stopped from outside while a limit held it, or it ended in words this module
    #: does not know. ``hit`` stays False. A caller that must never score a limit as a failure looks at both.
    held: bool = False

    @property
    def scope(self) -> str | None:
        """ "all", "model", or None when no limit was hit or held the run. An unnamed limit counts as one on every model."""
        if not (self.hit or self.held):
            return None
        return "all" if self.kind is None or self.kind in SHARED_WINDOWS else "model"

    def to_dict(self) -> dict:
        return {"hit": self.hit, "kind": self.kind, "scope": self.scope, "resets_at": self.resets_at,
                "paid_usage": self.paid_usage, "used": dict(self.used), "resets": dict(self.resets), "text": self.text,
                "held": self.held}


def _number(x: object) -> float | None:
    return float(x) if isinstance(x, (int, float)) and not isinstance(x, bool) else None


def read(path: str | os.PathLike) -> LimitState:
    """The limits as a Claude Code ``stream-json`` transcript shows them.

    A limit counts as hit only when it ended the run: a "rejected" event that a later request got
    past is not a hit. A missing or empty file gives an empty state. ``held`` is set when the plan
    was still refusing at the end of a run that did not end well and does not name a limit.
    """
    state = LimitState()
    rejected: LimitState | None = None
    ended_by_limit, ended_well = False, False
    try:
        fh = open(path, encoding="utf-8", errors="replace")
    except OSError:
        return state
    with fh:
        for line in fh:
            if '"rate_limit_event"' not in line and '"result"' not in line and '"rate_limit"' not in line:
                continue
            try:
                event = json.loads(line)
            except ValueError:
                continue
            if not isinstance(event, dict):
                continue
            if event.get("type") == "rate_limit_event":
                info = event.get("rate_limit_info")
                if not isinstance(info, dict):
                    continue
                for name, window in (info.get("unifiedWindows") or {}).items():
                    if isinstance(window, dict):
                        used, resets = _number(window.get("utilization")), _number(window.get("resetsAt"))
                        if used is not None:
                            state.used[name] = used
                        if resets is not None:
                            state.resets[name] = resets
                if info.get("isUsingOverage") is True:
                    state.paid_usage = True
                if info.get("status") == "rejected" and not info.get("isUsingOverage"):
                    rejected = LimitState(hit=True, kind=info.get("rateLimitType"), resets_at=_number(info.get("resetsAt")))
                elif info.get("status"):
                    rejected = None
            elif event.get("type") == "result":
                text = event.get("result") if isinstance(event.get("result"), str) else ""
                # A 429 alone is not enough: the API also sends it when requests come too fast.
                ended_by_limit = bool(event.get("is_error")) and (
                    event.get("api_error") == "usage_limit_reached" or bool(_LIMIT_TEXT.search(text)))
                ended_well = not event.get("is_error")
                state.text = text[:300] if ended_by_limit else ""
    if ended_by_limit:
        state.hit = True
        if rejected is not None:
            state.kind, state.resets_at = rejected.kind, rejected.resets_at
    elif rejected is not None and not ended_well:
        state.held = True
        state.kind, state.resets_at = rejected.kind, rejected.resets_at
    return state


def auth_status(binary: str = "claude", environ: "Mapping[str, str] | None" = None, timeout_s: float = 30.0) -> dict:
    """What the ``claude`` program says it is signed in with: the answer of ``claude auth status --json``.

    It holds ``loggedIn`` and ``authMethod``, which is "oauth_token" for the token variable,
    "claude.ai" for a sign-in with a plan that is kept on the machine, "api_key" for a key, and
    "none". No model is called. An empty dict means that the program could not say: it is not
    there, it is too old to know the command, or it did not answer with JSON.
    """
    try:
        out = subprocess.run([binary, "auth", "status", "--json"], capture_output=True, text=True, timeout=timeout_s,
                             stdin=subprocess.DEVNULL, env=None if environ is None else dict(environ))
        found = json.loads(out.stdout)
    except (OSError, subprocess.SubprocessError, ValueError):
        return {}
    return found if isinstance(found, dict) else {}


def check_plan_environment(environ: Mapping[str, str], need_token: bool = True,
                           status: "Mapping | None" = None) -> list[str]:
    """Problems with starting runs on a Claude plan from this environment. An empty list is good.

    ``status`` is what :func:`auth_status` returned. Pass it where the runs start on this machine
    itself, so that the machine's own sign-in counts as much as the token variable. A sign-in that
    is not a plan's is then a problem too. Without ``status`` only the variables are looked at, and
    ``need_token`` says whether the token variable must be there (in a container it must).
    """
    problems = []
    for name in BILLING_VARIABLES:
        if (environ.get(name) or "").strip():
            problems.append(f"{name} is set in this shell. With it a run would not use your plan and could cost money. "
                            f"Run `unset {name}` first.")
    has_token = bool((environ.get(PLAN_TOKEN) or "").strip())
    how = (f"Run `claude setup-token` where you are signed in, and put the token it prints in {PLAN_TOKEN}, "
           "in this shell only.")
    if status is None:
        if need_token and not has_token:
            problems.append(f"{PLAN_TOKEN} is not set. " + how)
        return problems
    method = (status.get("authMethod") or "") if status.get("loggedIn") else ""
    provider = status.get("apiProvider") or "firstParty"
    if method in PLAN_SIGN_INS and provider == "firstParty":
        return problems  # the token, or this machine's own sign-in with a plan
    if method and method != "none":
        problems.append(f"The claude program says it is signed in with '{method}'"
                        + (f" at '{provider}'" if provider != "firstParty" else "")
                        + ", which is not a Claude plan, so a run could cost money. Sign in with your plan (`claude`, "
                          f"then /login), or: {how[0].lower()}{how[1:]}")
    elif not has_token:
        problems.append(f"{PLAN_TOKEN} is not set, and the claude program "
                        + ("is not signed in on this machine. " if status else "could not say whether this machine is signed in. ")
                        + f"Sign in with your plan (`claude`, then /login), or: {how[0].lower()}{how[1:]}")
    return problems


def scrub(paths: Iterable[str | os.PathLike], token: str | None = None) -> list[str]:
    """Take sign-in tokens out of every file under ``paths``. Returns the files that held one.

    Commands that an agent runs in its container can read the token, because Claude Code needs it
    there. If one printed it, the token would be in the transcript. This removes ``token`` itself
    and anything that has the form of an Anthropic key or token.
    """
    found = []
    exact = token.strip().encode() if token and len(token.strip()) >= 16 else None
    for root in paths:
        root = os.fspath(root)
        files = [root] if os.path.isfile(root) else (
            os.path.join(folder, name) for folder, _dirs, names in os.walk(root) for name in names)
        for path in files:
            if os.path.islink(path):
                continue
            try:
                with open(path, "rb") as fh:
                    data = fh.read()
            except OSError:
                continue
            clean = data.replace(exact, REMOVED) if exact else data
            clean = _TOKEN.sub(REMOVED, clean)
            if clean != data:
                found.append(path)
                with open(path, "wb") as fh:
                    fh.write(clean)
    return found


def when(at: float | None) -> str:
    """A reset time for a person: "Sat 14:05 UTC (in 2 h 10 min)"."""
    if at is None:
        return "at an unknown time"
    left = max(0, int(at - time.time()))
    return f"{time.strftime('%a %H:%M UTC', time.gmtime(at))} (in {left // 3600} h {left % 3600 // 60} min)"
