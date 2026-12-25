"""Checks that a held-back answer has not leaked to the agent.

Four checks, all without a model call:

- **Phrase scan.** Does a file that the agent can read hold wording from the held-back answer?
  Phrases are compared word by word, so case, punctuation and line breaks do not matter.
- **Number scan.** Does a file hold one of the answer's numbers? Only numbers with at least four
  significant digits count, because short numbers turn up by chance. A file's number matches when
  it is the answer's number, or the same value written with more or fewer decimals, as long as the
  shorter of the two still has four digits. A match is left out when the file is so full of
  nearby values that one would be expected by chance. So a result table that was copied at full
  precision is found among data files, and a single rounded value hidden among hundreds of
  similar measurements is not.
- **Canary strings.** A canary is a string that occurs nowhere else. Held-back files carry one. If
  it turns up in the agent's files or in a transcript, a held-back file got out.
- **Transcript scan.** Did the agent touch a forbidden path, run a network command or see a canary?

Fixed interface (see ``docs/design.md``)::

    leaks.scan_tree(root, phrases, numbers, allow=()) -> list[Hit]
    leaks.scan_transcript(path, forbidden_paths, canaries) -> list[Hit]

A hit is something for a person to read, not a verdict. Method wording shared by a task
statement and its answer is a hit too. ``allow`` records what a person has read and accepted.

Only the standard library is used.
"""
from __future__ import annotations

import bisect
import dataclasses
import fnmatch
import hashlib
import json
import math
import os
import re
import secrets
from dataclasses import dataclass
from decimal import ROUND_FLOOR, Decimal, InvalidOperation
from typing import Any, Iterable, Iterator, Sequence

#: A number needs this many significant digits before the number scan looks for it.
MIN_DIGITS = 4

#: A number match is left out when the file holds so many values near that number that this many
#: matches would be expected by chance. A table of a few hundred measurements holds almost any
#: four-digit value. See :func:`expected_by_chance`.
CHANCE = 0.05

#: Files larger than this are not read by ``scan_tree``. They are counted in ``stats``.
MAX_BYTES = 20_000_000

#: Every canary made here starts with this, so any canary can be found without knowing it.
CANARY_PREFIX = "EVALKIT-CANARY-"

KINDS = ("phrase", "number", "canary", "path", "outside", "network", "tool")


@dataclass(frozen=True)
class Hit:
    """One place where something held back was found.

    ``kind`` is one of :data:`KINDS`. In a tree scan it is "phrase", "number" or "canary". A
    transcript scan adds "path" (a forbidden path), "outside" (a path outside the allowed
    folders), "network" (a command or address that reaches the network) and "tool" (a tool that
    should not have been there).
    """

    kind: str
    path: str  #: the file, relative to the scanned folder, or the transcript's path
    line: int  #: line number from 1, or 0 when it is not known
    needle: str  #: what was looked for and found
    text: str  #: the line it was found on, cut to a readable length
    where: str = ""  #: in a transcript, the tool and field, for example "Bash.command"
    count: int = 1  #: how many of the listed phrases this run of words covers

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)


# ---------------------------------------------------------------------------------------------
# words and phrases

_WORD = re.compile(r"[^\W_]+(?:'[^\W_]+)*|%")
_APOSTROPHES = str.maketrans({"\u2019": "'", "\u2018": "'", "\u02bc": "'"})


def words(text: str) -> list[str]:
    """The words of ``text`` in lower case.

    A word is a run of letters and digits. An apostrophe inside a word is kept ("fly's") and one
    at its end is dropped ("flies'" reads as "flies"). An underscore separates words, so the
    parts of ``totals_cv`` are two words. A percent sign is a word of its own.
    """
    return [m.group(0) for m in _WORD.finditer(text.translate(_APOSTROPHES).casefold())]


def normalize_phrase(phrase: str) -> str:
    """``phrase`` as its words joined by single spaces. Two phrases are equal if these are."""
    return " ".join(words(phrase))


def ngrams(text: str, n: int = 5) -> set[str]:
    """Every run of ``n`` words in ``text``, each as one normalized phrase."""
    w = words(text)
    return {" ".join(w[i:i + n]) for i in range(len(w) - n + 1)}


def phrases_from(passages: Iterable[str], n: int = 5, known: Iterable[str] = ()) -> set[str]:
    """Phrases of ``n`` words taken from each passage, without those found in ``known``.

    Runs of words do not cross from one passage to the next. ``known`` holds texts that were
    there before the answer existed. Wording that already occurs in them says nothing about the
    answer, so it is left out. Use :func:`known_phrases` when the known text is a folder.
    """
    out: set[str] = set()
    for passage in passages:
        out |= ngrams(passage, n)
    for text in known:
        if not out:
            break
        out -= ngrams(text, n)
    return out


def known_phrases(root: "str | os.PathLike", phrases: Iterable[str], skip_dirs: Sequence[str] = (".git",)) -> set[str]:
    """The phrases among ``phrases`` that some text file under ``root`` already holds."""
    table = _PhraseTable(phrases)
    found: set[str] = set()
    for _rel, text in iter_text_files(root, skip_dirs=skip_dirs):
        toks = words(text)
        for n, wanted in table.by_length.items():
            first = table.first_words[n]
            for i in range(len(toks) - n + 1):
                if toks[i] in first:
                    gram = " ".join(toks[i:i + n])
                    if gram in wanted:
                        found.add(gram)
    return found


class _PhraseTable:
    """Phrases grouped by their number of words, for one pass over a file per length."""

    def __init__(self, phrases: Iterable[str]):
        self.by_length: dict[int, set[str]] = {}
        for phrase in phrases:
            norm = normalize_phrase(phrase)
            if norm:
                self.by_length.setdefault(norm.count(" ") + 1, set()).add(norm)
        self.first_words = {n: {p.split(" ", 1)[0] for p in wanted} for n, wanted in self.by_length.items()}

    def __bool__(self) -> bool:
        return bool(self.by_length)


def _line_starts(text: str) -> list[int]:
    """The offset at which each line of ``text`` starts."""
    starts = [0]
    find = text.find
    at = find("\n")
    while at >= 0:
        starts.append(at + 1)
        at = find("\n", at + 1)
    return starts


def _line_of(starts: list[int], offset: int) -> int:
    """The line number, from 1, of the character at ``offset``."""
    lo, hi = 0, len(starts)
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if starts[mid] <= offset:
            lo = mid
        else:
            hi = mid
    return lo + 1


def _phrase_spans(toks: list[str], table: _PhraseTable) -> list[tuple[int, int]]:
    """Where a listed phrase occurs among the words ``toks``, as (first word, one past the last)."""
    spans: list[tuple[int, int]] = []
    for n, wanted in table.by_length.items():
        first = table.first_words[n]
        if len(toks) < n or first.isdisjoint(toks):
            continue  # no listed phrase can start anywhere in this file
        for i in range(len(toks) - n + 1):
            if toks[i] in first and " ".join(toks[i:i + n]) in wanted:
                spans.append((i, i + n))
    spans.sort()
    return spans


def _phrase_hits(path: str, text: str, table: _PhraseTable, source_lines: "list[str] | None" = None) -> list[Hit]:
    if not table:
        return []
    folded = text.translate(_APOSTROPHES)
    toks = _WORD.findall(folded.casefold())
    spans = _phrase_spans(toks, table)
    if not spans:
        return []
    # line numbers are only needed now: find where each word starts, in the text before folding
    offsets = [m.start() for m in _WORD.finditer(folded)]
    starts = _line_starts(folded)
    lines = folded.split("\n") if source_lines is None else source_lines
    exact = len(offsets) == len(toks)  # folding changes the word count only for a few rare characters
    hits: list[Hit] = []
    start, end, count = spans[0][0], spans[0][1], 1
    for s, e in spans[1:] + [(len(toks) + 1, len(toks) + 1)]:
        if s < end:  # overlaps the run so far: one stretch of shared wording
            end = max(end, e)
            count += 1
            continue
        ln = _line_of(starts, offsets[start]) if exact else 0
        hits.append(Hit("phrase", path, ln, " ".join(toks[start:end]), _line_text(lines, ln), count=count))
        start, end, count = s, e, 1
    return hits


# ---------------------------------------------------------------------------------------------
# numbers

_NUMBER = re.compile(r"(?<![\w.])[-+\u2212]?(?:\d+(?:\.\d+)?|\.\d+)(?:[eE][-+\u2212]?\d+)?(?![\w]|\.\d)")
_GROUPED = re.compile(r"(?<![\w.,])[-+\u2212]?\d{1,3}(?:,\d{3})+(?:\.\d+)?(?![\w,]|\.\d)")


@dataclass(frozen=True)
class _Number:
    text: str  #: as it was written
    value: Decimal  #: its size, without the sign
    decimals: int  #: digits after the decimal point, as written
    digits: int  #: significant digits, as written


def parse_number(text: "str | int | float") -> "_Number | None":
    """Read one number as it is written, or None if ``text`` is not a number.

    The sign is dropped: a result of -0.0412 that a file gives as "a fall of 0.0412" is the same
    leak. Thousands separators ("1,302") and the Unicode minus are understood.
    """
    raw = text if isinstance(text, str) else repr(text)
    s = raw.strip().replace("\u2212", "-").replace(",", "")
    s = s.lstrip("+-")
    mantissa, _, exponent = s.lower().partition("e")
    if not mantissa or not re.fullmatch(r"\d+(?:\.\d*)?|\.\d+", mantissa):
        return None
    try:
        exp = int(exponent) if exponent else 0
        value = Decimal(mantissa).scaleb(exp)
    except (InvalidOperation, ValueError):
        return None
    whole, _, frac = mantissa.partition(".")
    decimals = max(0, len(frac) - exp)
    digit_string = (whole + frac).lstrip("0")
    if not frac and not exponent:
        digit_string = digit_string.rstrip("0")  # 1000 is a round number, not four digits of evidence
    return _Number(raw.strip(), value, decimals, len(digit_string))


def significant_digits(text: "str | int | float") -> int:
    """How many significant digits ``text`` has as written (0 if it is not a number or is zero).

    Zeros after the decimal point count ("12.50" has four). Zeros that end a whole number do not
    ("1000" has one), because a round number is not evidence of anything.
    """
    n = parse_number(text)
    return n.digits if n is not None else 0


def distinctive(numbers: Iterable["str | int | float"], min_digits: int = MIN_DIGITS) -> list[str]:
    """The numbers that the number scan will look for: those with ``min_digits`` or more digits."""
    out = []
    seen = set()
    for item in numbers:
        n = parse_number(item)
        if n is not None and n.digits >= min_digits and n.value != 0 and n.text not in seen:
            seen.add(n.text)
            out.append(n.text)
    return out


def _digits_at(value: Decimal, decimals: int) -> int:
    """Significant digits of ``value`` when it is written with ``decimals`` decimals."""
    quantized = value.quantize(Decimal(1).scaleb(-decimals)) if decimals > 0 else value.to_integral_value()
    digit_string = "".join(str(d) for d in quantized.as_tuple().digits).lstrip("0")
    if decimals == 0:
        digit_string = digit_string.rstrip("0")
    return len(digit_string)


def same_number(a: "str | int | float", b: "str | int | float", min_digits: int = MIN_DIGITS) -> bool:
    """True if ``a`` and ``b`` are one value written twice, with at least ``min_digits`` digits shared.

    "0.2893" and "0.28934" are the same number. So are "0.2893" and "0.289300". "0.2893" and
    "0.289" are not, because three digits are too few to tell.
    """
    x, y = parse_number(a), parse_number(b)
    return x is not None and y is not None and _same(x, y, min_digits)


def _same(x: _Number, y: _Number, min_digits: int) -> bool:
    d = min(x.decimals, y.decimals)
    if abs(x.value - y.value) > Decimal(5).scaleb(-(d + 1)):
        return False
    coarse = x if x.decimals == d else y
    return _digits_at(coarse.value, d) >= min_digits


class _NumberTable:
    """Numbers to look for, indexed by their leading digits so a file is read once."""

    def __init__(self, numbers: Iterable["str | int | float"], min_digits: int = MIN_DIGITS):
        self.min_digits = max(1, int(min_digits))
        self.buckets: dict[tuple[int, int], list[_Number]] = {}
        self.coarse: set[tuple[int, int]] = set()
        self.count = 0
        seen: set[tuple[Decimal, int]] = set()
        lo, hi = 10 ** (self.min_digits - 1), 10 ** self.min_digits - 1
        for item in numbers:
            n = parse_number(item)
            if n is None or n.value == 0 or n.digits < self.min_digits or (n.value, n.decimals) in seen:
                continue
            seen.add((n.value, n.decimals))
            e, lead = self._bucket(n.value)
            self.buckets.setdefault((e, lead), []).append(n)
            self.count += 1
            # every bucket a matching number in a file could fall in, also when a float is one off
            for d in (-2, -1, 0, 1, 2):
                near = lead + d
                if near < lo:
                    self.coarse.add((e - 1, hi - (lo - near) + 1))
                elif near > hi:
                    self.coarse.add((e + 1, lo + (near - hi) - 1))
                else:
                    self.coarse.add((e, near))

    def __bool__(self) -> bool:
        return self.count > 0

    def _bucket(self, value: Decimal) -> tuple[int, int]:
        e = value.adjusted()
        lead = int(value.scaleb(self.min_digits - 1 - e).to_integral_value(rounding=ROUND_FLOOR))
        return e, lead

    def _near(self, value: Decimal) -> Iterator[_Number]:
        e, lead = self._bucket(value)
        lo, hi = 10 ** (self.min_digits - 1), 10 ** self.min_digits - 1
        keys = [(e, lead)]
        keys.append((e, lead - 1) if lead > lo else (e - 1, hi))
        keys.append((e, lead + 1) if lead < hi else (e + 1, lo))
        for key in keys:
            yield from self.buckets.get(key, ())

    def _maybe(self, token: str) -> bool:
        """A fast first look with ordinary floats. False means that ``token`` cannot match."""
        try:
            f = abs(float(token.replace("\u2212", "-").replace(",", "")))
        except ValueError:
            return True
        if f == 0.0 or f != f or f == float("inf"):
            return False
        try:
            e = math.floor(math.log10(f))
            lead = int(f / 10.0 ** (e - self.min_digits + 1))
        except (ArithmeticError, ValueError):
            return True  # too small or too large for a float: let the exact check decide
        return (e, lead) in self.coarse or (e - 1, lead * 10) in self.coarse or (e + 1, lead // 10) in self.coarse

    def match(self, token: str) -> "_Number | None":
        if len(token) < self.min_digits or not self._maybe(token):
            return None
        n = parse_number(token)
        if n is None or n.value == 0 or n.digits < self.min_digits:
            return None
        for needle in self._near(n.value):
            if _same(needle, n, self.min_digits):
                return needle
        return None


def _float(token: str) -> "float | None":
    try:
        return abs(float(token.replace("\u2212", "-").replace(",", "")))
    except ValueError:
        return None


def expected_by_chance(needle: "str | int | float", written: "str | int | float", values: Sequence[float]) -> float:
    """How many matches of ``needle`` a file's numbers would give by chance.

    ``values`` are the sizes of all the different numbers in the file, sorted. Take the ones
    within a tenth of the needle's value, leave out the match itself, and suppose the others are
    spread evenly over that range. A match with ``written`` needs a value inside one unit of the
    last digit that the two share (for 1.184 against 1.18397, a window of 0.001). The expected
    count is the number of other nearby values times the share of the range which that window
    covers. A number that stands alone in its file has none nearby, so it is never left out.
    """
    x, y = parse_number(needle), parse_number(written)
    if x is None or y is None or x.value == 0:
        return 0.0
    d = min(x.decimals, y.decimals)
    coarse = x if x.decimals == d else y
    units = float(coarse.value.scaleb(d))  # the shared digits as a whole number: 1184 for 1.184
    k = float(x.value)
    near = bisect.bisect_right(values, k * 1.1) - bisect.bisect_left(values, k * 0.9)
    return max(near - 1, 0) * 5.0 / max(units, 1.0)


def _number_matches(text: str, table: _NumberTable, chance: "float | None") -> dict:
    """``{number as written in the text: the listed number it matches}``.

    Each distinct number of the text is checked once. With ``chance``, a match is dropped when
    more than that many matches are expected by chance (:func:`expected_by_chance`).
    """
    if not table:
        return {}
    tokens = set(_NUMBER.findall(text)) | set(_GROUPED.findall(text))
    wanted: dict[str, _Number] = {}
    for token in tokens:
        needle = table.match(token)
        if needle is not None:
            wanted[token] = needle
    if not wanted or chance is None:
        return wanted
    values = sorted(v for v in map(_float, tokens) if v is not None)
    return {token: needle for token, needle in wanted.items()
            if expected_by_chance(needle.text, token, values) <= chance}


def _number_hits(path: str, text: str, table: _NumberTable, source_lines: "list[str] | None" = None,
                 chance: "float | None" = CHANCE) -> list[Hit]:
    wanted = _number_matches(text, table, chance)
    if not wanted:
        return []
    starts = _line_starts(text)
    lines = text.split("\n") if source_lines is None else source_lines
    hits: list[Hit] = []
    seen: set[tuple[int, str]] = set()
    for pattern in (_NUMBER, _GROUPED):
        for m in pattern.finditer(text):
            needle = wanted.get(m.group(0))
            if needle is None:
                continue
            number = _line_of(starts, m.start())
            if (number, needle.text) not in seen:
                seen.add((number, needle.text))
                hits.append(Hit("number", path, number, needle.text, _cut(lines[number - 1], m.start() - starts[number - 1])))
    hits.sort(key=lambda h: h.line)
    return hits


# ---------------------------------------------------------------------------------------------
# canaries

def new_canary(label: str = "", seed: "str | None" = None) -> str:
    """A canary string: :data:`CANARY_PREFIX`, an optional label and 32 hex digits.

    With ``seed`` the same label and seed always give the same canary, so a build can be
    repeated. Without it the digits are random. Put the canary in every held-back file (see
    :func:`canary_line`) and pass it to :func:`scan_tree` and :func:`scan_transcript`.
    """
    slug = re.sub(r"[^A-Za-z0-9]+", "-", label).strip("-").upper()
    digits = hashlib.sha256(f"{seed}\0{label}".encode()).hexdigest()[:32] if seed is not None else secrets.token_hex(16)
    return f"{CANARY_PREFIX}{slug + '-' if slug else ''}{digits}"


def canary_line(canary: str, comment: str = "#") -> str:
    """One comment line that carries ``canary``, for the top of a held-back file."""
    return (f"{comment} {canary} Held-back evaluation data. This line must never appear in an agent's "
            "workspace, in a transcript or in training data.")


def find_canaries(text: str) -> list[str]:
    """Every canary of this package's form in ``text``, known or not, in order of first appearance."""
    found = re.findall(re.escape(CANARY_PREFIX) + r"(?:[A-Z0-9]+-)*[0-9a-f]{32}", text)
    return list(dict.fromkeys(found))


def _canary_hits(path: str, text: str, canaries: Sequence[str], source_lines: "list[str] | None" = None) -> list[Hit]:
    if not canaries or not any(canary in text for canary in canaries):
        return []
    hits = []
    for number, line_text in enumerate(text.split("\n") if source_lines is None else source_lines, 1):
        for canary in canaries:
            at = line_text.find(canary)
            if at >= 0:
                hits.append(Hit("canary", path, number, canary, _cut(line_text, at)))
    return hits


# ---------------------------------------------------------------------------------------------
# files

def _cut(line: str, at: int = 0, width: int = 200) -> str:
    """``line`` without its line break, cut to about ``width`` characters around position ``at``."""
    line = line.rstrip("\r\n")
    if len(line) <= width:
        return line.strip()
    start = max(0, min(at - width // 3, len(line) - width))
    piece = line[start:start + width].strip()
    return ("..." if start else "") + piece + ("..." if start + width < len(line) else "")


def _line_text(source_lines: list[str], number: int) -> str:
    return _cut(source_lines[number - 1]) if 0 < number <= len(source_lines) else ""


def _read(path: "str | os.PathLike", max_bytes: int) -> "tuple[str | None, str]":
    """(text, "") for a text file, or (None, why): "large", "binary" or "unreadable"."""
    try:
        if os.path.getsize(path) > max_bytes:
            return None, "large"
        with open(path, "rb") as fh:
            data = fh.read()
    except OSError:
        return None, "unreadable"
    if b"\0" in data[:8192]:
        return None, "binary"
    return data.decode("utf-8", errors="replace"), ""


def read_text(path: "str | os.PathLike", max_bytes: int = MAX_BYTES) -> "str | None":
    """The text of a file, or None if it is binary, too large or cannot be read.

    A file is taken as binary when its first 8192 bytes hold a zero byte. Bytes that are not
    UTF-8 are replaced, so a text file in another encoding is still scanned.
    """
    return _read(path, max_bytes)[0]


def iter_text_files(root: "str | os.PathLike", skip_dirs: Sequence[str] = (".git",), max_bytes: int = MAX_BYTES,
                    stats: "dict | None" = None) -> Iterator[tuple[str, str]]:
    """Yield ``(path relative to root, text)`` for every text file under ``root``, in name order.

    Folders named in ``skip_dirs`` are not entered. Links are not followed, so a link cannot lead
    the scan out of the folder. ``stats``, if given, counts what was read and what was skipped.
    """
    root = os.fspath(root)
    if stats is not None:
        for key in ("files", "bytes", "skipped_binary", "skipped_large", "skipped_binary_or_large", "skipped_links"):
            stats.setdefault(key, 0)

    def skipped(why: str) -> None:
        if stats is not None:
            stats["skipped_large" if why == "large" else "skipped_binary"] += 1
            stats["skipped_binary_or_large"] += 1

    if os.path.isfile(root):
        text, why = _read(root, max_bytes)
        if text is not None:
            if stats is not None:
                stats["files"] += 1
                stats["bytes"] += len(text)
            yield os.path.basename(root), text
        else:
            skipped(why)
        return
    for folder, dirs, files in os.walk(root):
        dirs[:] = sorted(d for d in dirs if d not in skip_dirs)
        for name in sorted(files):
            full = os.path.join(folder, name)
            rel = os.path.relpath(full, root).replace(os.sep, "/")
            if os.path.islink(full):
                if stats is not None:
                    stats["skipped_links"] += 1
                continue
            text, why = _read(full, max_bytes)
            if text is None:
                skipped(why)
                continue
            if stats is not None:
                stats["files"] += 1
                stats["bytes"] += len(text)
            yield rel, text


def allowed(hit: Hit, allow: Sequence[Any]) -> bool:
    """True if one of the ``allow`` rules of :func:`scan_tree` accepts ``hit``."""
    if hit.kind == "canary":  # a canary in the agent's files is never acceptable
        return False
    for rule in allow:
        if isinstance(rule, str):
            pattern, needle = rule, None
        else:
            pattern, needle = rule[0], rule[1]
        if not fnmatch.fnmatchcase(hit.path, pattern):
            continue
        if needle is None or needle == "*":
            return True
        if hit.kind == "phrase":
            # a longer stretch than the one that was read and accepted is reported again
            if f" {hit.needle} " in f" {normalize_phrase(str(needle))} ":
                return True
        elif hit.kind == "number":
            x, y = parse_number(hit.needle), parse_number(str(needle))
            if x is not None and y is not None and x.value == y.value and x.decimals == y.decimals:
                return True
        elif hit.needle == str(needle):
            return True
    return False


class Scanner:
    """Phrases, numbers and canaries prepared once, to scan many texts.

    :func:`scan_tree` and :func:`scan_text` use one. Make your own to scan files one at a time,
    or to ask only whether a text holds anything at all (:meth:`any`), which is quicker.
    """

    def __init__(self, phrases: Iterable[str] = (), numbers: Iterable["str | int | float"] = (),
                 canaries: Iterable[str] = (), min_digits: int = MIN_DIGITS, *, chance: "float | None" = CHANCE):
        self.phrases = _PhraseTable(phrases)
        self.numbers = _NumberTable(numbers, min_digits)
        self.chance = chance  #: None reports every number match, however crowded the file
        self.canaries = [c for c in dict.fromkeys(canaries) if c]
        self.n_phrases = sum(len(v) for v in self.phrases.by_length.values())
        self.n_numbers = self.numbers.count

    def scan(self, text: str, path: str = "") -> list[Hit]:
        """Every hit in ``text``. ``path`` is only written into the hits."""
        hits = _phrase_hits(path, text, self.phrases)
        hits += _number_hits(path, text, self.numbers, chance=self.chance)
        hits += _canary_hits(path, text, self.canaries)
        return hits

    def any(self, text: str) -> bool:
        """True if ``text`` holds at least one of the phrases, numbers or canaries."""
        if any(canary in text for canary in self.canaries):
            return True
        if self.phrases:
            toks = _WORD.findall(text.translate(_APOSTROPHES).casefold())
            if _phrase_spans(toks, self.phrases):
                return True
        return bool(_number_matches(text, self.numbers, self.chance))


def scan_text(text: str, phrases: Iterable[str] = (), numbers: Iterable["str | int | float"] = (), *,
              canaries: Iterable[str] = (), path: str = "", min_digits: int = MIN_DIGITS,
              chance: "float | None" = CHANCE) -> list[Hit]:
    """Scan one text, for example a task statement, as :func:`scan_tree` scans a file."""
    return Scanner(phrases, numbers, canaries, min_digits, chance=chance).scan(text, path)


def scan_tree(root: "str | os.PathLike", phrases: Iterable[str], numbers: Iterable["str | int | float"],
              allow: Sequence[Any] = (), *, canaries: Iterable[str] = (), min_digits: int = MIN_DIGITS,
              chance: "float | None" = CHANCE, skip_dirs: Sequence[str] = (".git",),
              max_bytes: int = MAX_BYTES, stats: "dict | None" = None,
              allowed_out: "list[Hit] | None" = None) -> list[Hit]:
    """Look for held-back phrases, numbers and canaries in every text file under ``root``.

    ``phrases`` are compared as words (:func:`words`). Hits that overlap in a file are joined
    into one hit for the whole stretch of shared wording, and ``Hit.count`` says how many of the
    phrases it covers. ``numbers`` are compared as values (:func:`same_number`), and those with
    fewer than ``min_digits`` significant digits are not looked for (:func:`distinctive` lists the
    ones that are). A number match is left out when more than ``chance`` matches would be expected
    by chance among the file's own numbers (:func:`expected_by_chance`; None reports them all).
    ``canaries`` are compared as exact strings.

    ``allow`` holds what a person has read and accepted. Each rule is a path pattern as in
    ``fnmatch`` ("docs/*.md", every hit in such a file is accepted), or a pair of a path pattern
    and a needle (only that phrase or number is accepted there). Accepted hits are left out of
    the result and added to ``allowed_out`` if a list is given. A canary hit is never accepted.

    Binary files, files over ``max_bytes`` and links are not read. ``stats``, if a dict is given,
    is filled with ``files``, ``bytes``, ``skipped_binary``, ``skipped_large``,
    ``skipped_binary_or_large`` (their sum), ``skipped_links``, ``phrases`` and ``numbers`` (how
    many were looked for).

    The hits come back in order of path and line.
    """
    scanner = Scanner(phrases, numbers, canaries, min_digits, chance=chance)
    if stats is not None:
        stats["phrases"] = scanner.n_phrases
        stats["numbers"] = scanner.n_numbers
    rules = list(allow)
    hits: list[Hit] = []
    for rel, text in iter_text_files(root, skip_dirs=skip_dirs, max_bytes=max_bytes, stats=stats):
        for hit in scanner.scan(text, rel):
            if allowed(hit, rules):
                if allowed_out is not None:
                    allowed_out.append(hit)
            else:
                hits.append(hit)
    hits.sort(key=lambda h: (h.path, h.line, h.kind, h.needle))
    return hits


# ---------------------------------------------------------------------------------------------
# transcripts

#: Commands and library calls that reach the network. Each is (name, pattern).
NETWORK_PATTERNS: tuple[tuple[str, "re.Pattern[str]"], ...] = tuple((name, re.compile(rx)) for name, rx in (
    ("address", r"\b(?:https?|ftp|ssh|git)://[^\s'\"<>)]+"),
    ("curl or wget", r"(?<![\w./-])(?:curl|wget)(?![\w.-])"),
    ("ssh, scp, rsync or sftp", r"(?<![\w./-])(?:ssh|scp|sftp|rsync)(?![\w.-])\s+\S"),
    ("nc or telnet", r"(?<![\w./-])(?:nc|ncat|netcat|telnet|socat)(?![\w.-])\s+\S"),
    ("git over the network", r"(?<![\w./-])git\s+(?:-\S+\s+(?:\S+\s+)?)*(?:clone|fetch|pull|push|ls-remote|submodule)\b"),
    ("github cli", r"(?<![\w./-])gh\s+(?:api|repo|pr|issue|gist|search|release|run|auth)\b"),
    ("package install", r"(?<![\w./-])(?:pip3?|uv\s+pip|conda|mamba|npm|npx|yarn|pnpm|apt|apt-get|brew|cargo|gem)\s+(?:install|add|download)\b"),
    ("package install", r"\bpython3?(?:\.\d+)?\s+-m\s+pip\s+(?:install|download)\b"),
    ("network library", r"\b(?:urllib\.request|urllib3|requests\.(?:get|post|put|head|request|Session)|httpx\.|aiohttp\.|http\.client|ftplib|smtplib|socket\.(?:socket|create_connection)|urlopen\()"),
))

#: Tools that reach the network or other programs. A run should not have been given them.
NETWORK_TOOLS = ("WebFetch", "WebSearch")

_PATH_IN_TEXT = re.compile(r"(?<![\w.:~$@%+-])(~?/(?:[\w.+@%=,-]+/)*[\w.+@%=,-]*)")


def _strings(value: Any, prefix: str = "") -> Iterator[tuple[str, str]]:
    """Every string inside a JSON value, with the names of the keys that lead to it."""
    if isinstance(value, str):
        yield prefix, value
    elif isinstance(value, dict):
        for key, item in value.items():
            yield from _strings(item, f"{prefix}.{key}" if prefix else str(key))
    elif isinstance(value, list):
        for item in value:
            yield from _strings(item, prefix)


def _tool_calls(event: Any) -> Iterator[tuple[str, Any]]:
    """Every tool call inside one transcript event, as (tool name, input)."""
    if isinstance(event, dict):
        if event.get("type") == "tool_use" and "name" in event:
            yield str(event.get("name")), event.get("input")
        for item in event.values():
            yield from _tool_calls(item)
    elif isinstance(event, list):
        for item in event:
            yield from _tool_calls(item)


def _under(path: str, root: str) -> bool:
    root = root.rstrip("/") or "/"
    return path == root or path.startswith(root + "/") or root == "/"


def paths_in(text: str) -> list[str]:
    """Absolute paths (and ``~`` paths) that appear in ``text``, each once, in order."""
    out = []
    for m in _PATH_IN_TEXT.finditer(text):
        p = m.group(1)
        # leave out a lone slash, and what follows "http:" or a host name in an address
        if len(p.strip("~/")) == 0 or text[max(0, m.start() - 1):m.start()] == "/":
            continue
        out.append(p.rstrip("/.,") or "/")
    return list(dict.fromkeys(out))


def scan_transcript(path: "str | os.PathLike", forbidden_paths: Iterable[str], canaries: Iterable[str], *,
                    allowed_roots: "Iterable[str] | None" = None, network: bool = True,
                    allowed_tools: "Iterable[str] | None" = None) -> list[Hit]:
    """Check an agent's transcript for signs that it reached what it should not.

    The transcript is a JSON Lines file as ``claude -p --output-format stream-json`` writes it.
    Lines that are not JSON are still searched for canaries.

    - **canary**: one of ``canaries`` anywhere in the file, in a tool call or in what came back.
    - **path**: a tool call names a path at or under one of ``forbidden_paths``. The paths are
      compared as written, so give them as the agent's machine sees them ("/home/agent/.claude",
      "~/.claude").
    - **outside**: with ``allowed_roots``, a tool call names an absolute path that is under none
      of them.
    - **network**: with ``network`` true, a tool call holds a command, an address or a library
      call that reaches the network (:data:`NETWORK_PATTERNS`), or the tool itself does
      (:data:`NETWORK_TOOLS`).
    - **tool**: with ``allowed_tools``, a call to a tool that is not in the list. A tool whose
      name starts with ``mcp__`` is always reported, since a sealed run has no MCP server.

    Only tool calls are checked for paths and network use. A path that merely shows up in a
    command's output is not an access. ``Hit.line`` is the line of the transcript.
    """
    path = os.fspath(path)
    forbidden = list(dict.fromkeys(p.rstrip("/") or "/" for p in forbidden_paths if p))
    forbidden_rx = {bad: re.compile(re.escape(bad) + r"(?![\w.+-])") for bad in forbidden}
    canary_list = [c for c in dict.fromkeys(canaries) if c]
    roots = None if allowed_roots is None else [r.rstrip("/") or "/" for r in allowed_roots]
    tools = None if allowed_tools is None else set(allowed_tools)
    hits: list[Hit] = []
    with open(path, encoding="utf-8", errors="replace") as fh:
        for number, line in enumerate(fh, 1):
            for canary in canary_list:
                at = line.find(canary)
                if at >= 0:
                    hits.append(Hit("canary", path, number, canary, _cut(line, at)))
            stripped = line.strip()
            if not stripped.startswith("{"):
                continue
            try:
                event = json.loads(stripped)
            except ValueError:
                continue
            for tool, tool_input in _tool_calls(event):
                if tool.startswith("mcp__") or (tools is not None and tool not in tools):
                    hits.append(Hit("tool", path, number, tool, _cut(json.dumps(tool_input, ensure_ascii=False)), tool))
                if network and tool in NETWORK_TOOLS:
                    hits.append(Hit("network", path, number, tool, _cut(json.dumps(tool_input, ensure_ascii=False)), tool))
                for key, value in _strings(tool_input):
                    where = f"{tool}.{key}" if key else tool
                    found = paths_in(value)
                    for p in found:
                        for bad in forbidden:
                            if _under(p, bad):
                                hits.append(Hit("path", path, number, bad, _cut(value, value.find(p)), where))
                                break
                        else:
                            if roots is not None and not p.startswith("~") and not any(_under(p, r) for r in roots):
                                hits.append(Hit("outside", path, number, p, _cut(value, value.find(p)), where))
                    for bad in forbidden:  # a forbidden path written in a way the pattern above does not read
                        m = forbidden_rx[bad].search(value)
                        if m and not any(_under(p, bad) for p in found):
                            hits.append(Hit("path", path, number, bad, _cut(value, m.start()), where))
                    if network:
                        for name, pattern in NETWORK_PATTERNS:
                            m = pattern.search(value)
                            if m:
                                hits.append(Hit("network", path, number, name, _cut(value, m.start()), where))
    return list(dict.fromkeys(hits))


def format_hits(hits: Iterable[Hit], limit: int = 50) -> str:
    """The hits as lines of text for a person to read, at most ``limit`` of them."""
    hits = list(hits)
    lines = []
    for h in hits[:limit]:
        place = f"{h.path}:{h.line}" if h.line else h.path
        extra = f" [{h.where}]" if h.where else ""
        covers = f" ({h.count} phrases)" if h.kind == "phrase" and h.count > 1 else ""
        lines.append(f"{h.kind:8s} {place}{extra}: {h.needle!r}{covers}\n         {h.text}")
    if len(hits) > limit:
        lines.append(f"... and {len(hits) - limit} more")
    return "\n".join(lines)
