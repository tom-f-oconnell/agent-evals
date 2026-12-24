"""A dated price table and the cost of a run in US dollars.

Fixed interface (see ``docs/design.md``)::

    pricing.cost_usd(model, tokens, prompt_tokens_max=None) -> float

``tokens`` is the dict kept in a ``RunRecord``: ``input``, ``cache_write``, ``cache_read`` and
``output``, with ``cache_write_1h`` as an optional part of ``cache_write``.

Prices change. Each row says from which day it holds and where it was read, and a new price is a
new row, never an edit of an old one. ``cost_usd(..., on="2027-02-01")`` uses the row in force on
that day, so old runs can be costed at the prices they were run under.

Only the standard library is used.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date, datetime

PER = 1_000_000  #: prices are in US dollars per this many tokens


@dataclass(frozen=True)
class Price:
    """Prices for one model from one day on, in US dollars per million tokens."""

    model: str  #: canonical model id, for example "claude-sonnet-5-6"
    input: float  #: input that is neither read from nor written to the cache
    cache_write: float  #: input written to the cache with the five-minute lifetime
    cache_read: float  #: input read from the cache
    output: float
    since: str  #: first day the row holds, as YYYY-MM-DD
    source: str  #: where the numbers were read
    cache_write_1h: float | None = None  #: one-hour cache writes; None means twice `input`
    long_prompt_over: int | None = None  #: a prompt with more tokens than this is billed at a higher rate
    long_prompt_factor: float = 1.0  #: what every price is multiplied by for such a prompt

    def write_1h(self) -> float:
        return 2 * self.input if self.cache_write_1h is None else self.cache_write_1h


_PAGE = "platform.claude.com/docs/en/about-claude/pricing, read on 2026-12-24"

#: Oldest first for each model. Add rows, do not change them.
#: Columns: input, five-minute cache write, cache read, output, then the one-hour cache write.
PRICES: tuple[Price, ...] = (
    Price("claude-fable-5-2", 8.00, 10.00, 0.20, 40.00, "2026-12-24", _PAGE, cache_write_1h=16.00),
    Price("claude-opus-5-6", 4.00, 5.00, 0.20, 20.00, "2026-12-24", _PAGE, cache_write_1h=8.00),
    Price("claude-sonnet-5-6", 2.00, 2.50, 0.10, 10.00, "2026-12-24", _PAGE, cache_write_1h=4.00),
    # Haiku 5.5 is priced by prompt length. A request whose prompt (input plus cache reads plus
    # cache writes) is over 100,000 tokens pays five times every price below.
    Price("claude-haiku-5-5", 0.10, 0.125, 0.01, 0.50, "2026-12-24", _PAGE, cache_write_1h=0.20,
          long_prompt_over=100_000, long_prompt_factor=5.0),
    # The stub agent used in tests and dry runs. It costs nothing.
    Price("stub", 0.0, 0.0, 0.0, 0.0, "2000-01-01", "evalkit stub agent"),
)

#: Short names and other spellings, all lower case.
ALIASES = {
    "fable": "claude-fable-5-2",
    "fable-5-2": "claude-fable-5-2",
    "fable-5.2": "claude-fable-5-2",
    "opus": "claude-opus-5-6",
    "opus-5-6": "claude-opus-5-6",
    "opus-5.6": "claude-opus-5-6",
    "sonnet": "claude-sonnet-5-6",
    "sonnet-5-6": "claude-sonnet-5-6",
    "sonnet-5.6": "claude-sonnet-5-6",
    "haiku": "claude-haiku-5-5",
    "haiku-5-5": "claude-haiku-5-5",
    "haiku-5.5": "claude-haiku-5-5",
}


class UnknownModel(KeyError):
    """No price is known for this model."""

    def __str__(self) -> str:  # KeyError would show the message in quotes
        return str(self.args[0]) if self.args else ""


def canonical(model: str) -> str:
    """The model id that the price table uses.

    Accepts the plain id, a short name ("sonnet"), a provider prefix as Harbor writes it
    ("anthropic/claude-sonnet-5-6"), a Bedrock id ("us.anthropic.claude-sonnet-5-6-v1:0"), a dated
    id ("claude-sonnet-5-6-20261001") and the "[1m]" suffix of Claude Code.
    """
    if not isinstance(model, str) or not model.strip():
        raise UnknownModel(f"no model name given: {model!r}")
    name = model.strip().lower()
    name = re.sub(r"\[[^\]]*\]$", "", name)  # claude-sonnet-5-6[1m]
    name = name.rsplit("/", 1)[-1]  # anthropic/claude-...
    name = re.sub(r"^(?:[a-z]{2,6}\.)?anthropic\.", "", name)  # us.anthropic.claude-...
    name = re.sub(r"-v\d+(?::\d+)?$", "", name)  # ...-v1:0
    name = re.sub(r"@\d{8}$", "", name)  # ...@20261001
    name = re.sub(r"-\d{8}$", "", name)  # ...-20261001
    name = re.sub(r"-latest$", "", name)
    if name == "stub" or name.startswith(("stub-", "stub_", "stub:")):
        return "stub"  # "stub-strong", "stub-weak" and so on are all the stub agent
    return ALIASES.get(name, name)


def _day(on: "str | date | datetime | None") -> str:
    if on is None:
        return date.today().isoformat()
    if isinstance(on, datetime):
        return on.date().isoformat()
    if isinstance(on, date):
        return on.isoformat()
    return str(on)[:10]  # also takes a full ISO time such as RunRecord.started_at


def price(model: str, on: "str | date | datetime | None" = None) -> Price:
    """The price row for ``model`` in force on day ``on`` (today if None)."""
    name = canonical(model)
    rows = [p for p in PRICES if p.model == name]
    if not rows:
        known = sorted({p.model for p in PRICES})
        raise UnknownModel(f"no price for model {model!r} (looked up as {name!r}); known models: {known}")
    day = _day(on)
    in_force = [p for p in rows if p.since <= day]
    if not in_force:
        # A run dated before the first row we have: the oldest row is the best we know.
        return min(rows, key=lambda p: p.since)
    return max(in_force, key=lambda p: p.since)


def models() -> list[str]:
    """Canonical ids of the models that have a price, without the stub."""
    return sorted({p.model for p in PRICES if p.model != "stub"})


def cost_usd(model: str, tokens: dict, prompt_tokens_max: int | None = None, *,
             on: "str | date | datetime | None" = None) -> float:
    """What ``tokens`` cost for ``model``, in US dollars.

    ``prompt_tokens_max`` is the largest prompt of the run (input plus cache reads plus cache
    writes of a single request), if known. It matters only for a model that bills long prompts at
    a higher rate. When it is over the model's limit the whole run is costed at the higher rate,
    which is an upper bound. When it is None the base rate is used, which is a lower bound. Use
    :func:`cost_usd_requests` for the exact figure when the usage of each request is known.
    """
    row = price(model, on)
    factor = 1.0
    if row.long_prompt_over is not None and prompt_tokens_max is not None and prompt_tokens_max > row.long_prompt_over:
        factor = row.long_prompt_factor
    get = lambda key: _count(tokens, key)  # noqa: E731
    write_1h = min(get("cache_write_1h"), get("cache_write"))
    dollars = (
        get("input") * row.input
        + (get("cache_write") - write_1h) * row.cache_write
        + write_1h * row.write_1h()
        + get("cache_read") * row.cache_read
        + get("output") * row.output
    ) / PER
    return dollars * factor


def cost_usd_requests(model: str, requests: "list[dict]", *, on: "str | date | datetime | None" = None) -> float:
    """The cost of a run from the usage of each request in it.

    Each item is a ``tokens`` dict for one request. A request whose own prompt is over the model's
    long-prompt limit is costed at the higher rate, the others at the base rate.
    """
    total = 0.0
    for tokens in requests:
        total += cost_usd(model, tokens, prompt_tokens(tokens), on=on)
    return total


def prompt_tokens(tokens: dict) -> int:
    """The size of a request's prompt: input plus cache reads plus cache writes."""
    return _count(tokens, "input") + _count(tokens, "cache_read") + _count(tokens, "cache_write")


def _count(tokens: dict, key: str) -> int:
    value = (tokens or {}).get(key, 0) or 0
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value < 0:
        raise ValueError(f"tokens[{key!r}] must be a number of 0 or more, got {value!r}")
    return value


def table() -> str:
    """The rows in force today, as Markdown. Reports print it next to any dollar figure."""
    lines = [
        "| model | input | cache write | cache read | output | since | source |",
        "|---|---|---|---|---|---|---|",
    ]
    for name in models():
        p = price(name)
        note = ""
        if p.long_prompt_over is not None:
            note = f" Prompts over {p.long_prompt_over:,} tokens cost {p.long_prompt_factor:g} times this."
        lines.append(
            f"| {p.model} | ${p.input:g} | ${p.cache_write:g} | ${p.cache_read:g} | ${p.output:g} | {p.since} | {p.source}.{note} |"
        )
    return "\n".join(lines)
