"""Tests of evalkit.leaks: the phrase scan, the number scan, canary strings and the transcript scan."""
import json
import os

import pytest

from evalkit import leaks


# ---------------------------------------------------------------------------------------------
# words and phrases

def test_words_ignore_case_punctuation_and_line_breaks():
    assert leaks.words("The flies' range,\n  on 6 of 8 WIRINGS; top 1 % share.") == [
        "the", "flies", "range", "on", "6", "of", "8", "wirings", "top", "1", "%", "share"]
    assert leaks.words("fly's totals_cv E127") == ["fly's", "totals", "cv", "e127"]
    assert leaks.words("the fly\u2019s") == ["the", "fly's"]
    assert leaks.normalize_phrase("  No  power,\nup to 3 ") == "no power up to 3"


def test_ngrams_and_phrases_from_drop_known_wording():
    assert leaks.ngrams("a b c d", 3) == {"a b c", "b c d"}
    assert leaks.ngrams("a b", 3) == set()
    got = leaks.phrases_from(["the gate was closed today", "it stays closed"], n=3, known=["Earlier: the gate was open."])
    assert "the gate was" not in got  # already there before the answer existed
    assert {"gate was closed", "was closed today", "it stays closed"} <= got
    # runs of words do not cross from one passage to the next
    assert "closed today it" not in got


def test_known_phrases_reads_a_folder(tmp_path):
    (tmp_path / "old.md").write_text("The exponent was\nfixed beforehand, as always.\n")
    found = leaks.known_phrases(tmp_path, ["was fixed beforehand", "never seen before"])
    assert found == {"was fixed beforehand"}


# ---------------------------------------------------------------------------------------------
# the tree scan

def _tree(tmp_path):
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "script.py").write_text(
        'def gate(rows):\n'
        '    """No power up to 3 does it, and the amplitudes\n'
        '    pass the flies\' first."""\n'
        '    raise NotImplementedError\n')
    (tmp_path / "notes.md").write_text("Totals came to 0.28934 on wiring 3.\nNothing else here.\n")
    (tmp_path / "data.bin").write_bytes(b"\x00\x01 0.28934 no power up to 3 does it")
    (tmp_path / ".git").mkdir()
    (tmp_path / ".git" / "packed").write_text("no power up to 3 does it 0.28934")
    return tmp_path


def test_scan_tree_finds_a_phrase_across_a_line_break(tmp_path):
    root = _tree(tmp_path)
    # the phrase starts on line 2 of the file and ends on line 3, with other case and punctuation
    hits = leaks.scan_tree(root, ["The amplitudes PASS the flies first"], [])
    assert [(h.kind, h.path, h.line, h.needle) for h in hits] == [
        ("phrase", "pkg/script.py", 2, "the amplitudes pass the flies first")]
    assert "No power up to 3" in hits[0].text
    # wording that is not there is not found
    assert leaks.scan_tree(root, ["the amplitudes pass the flies second"], []) == []


def test_overlapping_phrases_are_joined_and_counted(tmp_path):
    (tmp_path / "a.txt").write_text("one two three four five six seven\nand later one two three again\n")
    hits = leaks.scan_tree(tmp_path, ["one two three", "two three four", "three four five", "six seven"], [])
    assert [(h.needle, h.count, h.line) for h in hits] == [
        ("one two three four five", 3, 1), ("six seven", 1, 1), ("one two three", 1, 2)]


def test_scan_tree_number_rules(tmp_path):
    root = _tree(tmp_path)
    stats = {}
    hits = leaks.scan_tree(root, [], ["0.2893", "0.289", "17"], stats=stats)
    # 0.2893 is found as 0.28934; 0.289 and 17 have too few digits to be looked for
    assert [(h.kind, h.path, h.line, h.needle) for h in hits] == [("number", "notes.md", 1, "0.2893")]
    assert stats["numbers"] == 1 and stats["phrases"] == 0
    # the binary file and the .git folder were not read
    assert stats["files"] == 2 and stats["skipped_binary_or_large"] == 1


@pytest.mark.parametrize("needle, text, found", [
    ("0.2893", "x = 0.28934", True),            # more decimals in the file
    ("0.28934", "about 0.2893 here", True),     # fewer in the file, four digits still shared
    ("0.28934", "about 0.289 here", False),     # three digits are too few
    ("0.2893", "0.2894", False),
    ("-0.04123", "a fall of 0.04123", True),    # the sign does not matter
    ("0.04123", "\u22120.04123", True),         # Unicode minus
    ("1302", "in 1,302 commits", True),         # thousands separator
    ("1.25e-3", "0.00125", False),              # three digits
    ("1.234e-3", "0.001234", True),
    ("0.001234", "1.234e-03", True),
    ("2143", "v2143", False),                   # part of a word
    ("2143", "E2143_x.py", False),
    ("1.375", "version 1.375.2", False),        # a version string is not a number
    ("2026", "on 2026-11-22", True),            # a date's year is a whole number of four digits
    ("1000", "1000 draws", False),              # round whole numbers are not looked for
    ("12.50", "12.5", False),                   # the file shows three digits only
    ("12.50", "12.500", True),
    ("0.9999", "1.0000", False),
    ("1.0000", "0.99996", True),                # rounds to it at four decimals
    ("3.1416", "3.14159265", True),
])
def test_number_matching(tmp_path, needle, text, found):
    (tmp_path / "f.txt").write_text(text + "\n")
    hits = leaks.scan_tree(tmp_path, [], [needle])
    assert bool(hits) is found, (needle, text, hits)
    if found:
        assert hits[0].needle == needle and hits[0].kind == "number"


def test_same_number_and_digits_helpers():
    assert leaks.same_number("0.2893", "0.28934") and not leaks.same_number("0.2893", "0.289")
    assert leaks.same_number("0.36", "0.360", min_digits=2) and not leaks.same_number("0.36", "0.360")
    assert [leaks.significant_digits(x) for x in ("1000", "12.50", "0.0312", "1e-05", "1,302", "abc", "0.000")] == [
        1, 4, 3, 1, 4, 0, 0]
    assert leaks.distinctive(["0.357", "1.375", "2143", "1000", 0.12345, "1.375", "n/a"]) == ["1.375", "2143", "0.12345"]
    assert leaks.distinctive(["0.357"], min_digits=3) == ["0.357"]


def test_allow_rules_and_allowed_out(tmp_path):
    root = _tree(tmp_path)
    phrases, numbers = ["no power up to 3 does it"], ["0.2893"]
    assert len(leaks.scan_tree(root, phrases, numbers)) == 2
    # a path pattern accepts every hit in matching files
    assert [h.path for h in leaks.scan_tree(root, phrases, numbers, allow=["pkg/*.py"])] == ["notes.md"]
    # a pair accepts one needle in matching files, and the rest is still reported
    accepted = []
    left = leaks.scan_tree(root, phrases, numbers, allow=[("*.md", "0.2893"), ("pkg/*", "something else")],
                           allowed_out=accepted)
    assert [h.path for h in left] == ["pkg/script.py"] and [h.needle for h in accepted] == ["0.2893"]
    # a phrase rule covers the stretch that was read, and shorter stretches inside it
    assert not leaks.scan_tree(root, phrases, [], allow=[("pkg/script.py", "No power up to 3 does it, and more")])
    # but a longer stretch than the one accepted is reported again
    assert leaks.scan_tree(root, phrases, [], allow=[("pkg/script.py", "power up to 3")])


def test_links_are_not_followed(tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.txt").write_text("the answer is 0.28934")
    root = tmp_path / "root"
    root.mkdir()
    os.symlink(outside / "secret.txt", root / "link.txt")
    os.symlink(outside, root / "linkdir")
    stats = {}
    assert leaks.scan_tree(root, [], ["0.28934"], stats=stats) == []
    assert stats["skipped_links"] == 1 and stats["files"] == 0


def test_scan_text_is_the_same_scan_for_one_string():
    hits = leaks.scan_text("Keep the one that places more photos: 21 of 44.", ["places more photos"], ["44"],
                           path="statement.md", min_digits=2)
    assert [(h.kind, h.needle, h.path, h.line) for h in hits] == [
        ("phrase", "places more photos", "statement.md", 1), ("number", "44", "statement.md", 1)]


# ---------------------------------------------------------------------------------------------
# canaries

def test_canaries_are_repeatable_with_a_seed_and_found_in_text(tmp_path):
    a = leaks.new_canary("E127 key", seed="s1")
    assert a == leaks.new_canary("E127 key", seed="s1") != leaks.new_canary("E127 key", seed="s2")
    assert a.startswith(leaks.CANARY_PREFIX + "E127-KEY-") and len(a.rsplit("-", 1)[1]) == 32
    b = leaks.new_canary()
    assert b != leaks.new_canary() and b.startswith(leaks.CANARY_PREFIX)
    line = leaks.canary_line(a)
    assert line.startswith("# ") and a in line and "\n" not in line
    assert leaks.find_canaries(f"x {a} y {b}\n{a}") == [a, b]

    (tmp_path / "held_back.py").write_text(line + "\nprint(1)\n")
    hits = leaks.scan_tree(tmp_path, [], [], canaries=[a, b])
    assert [(h.kind, h.path, h.line, h.needle) for h in hits] == [("canary", "held_back.py", 1, a)]
    # nothing accepts a canary
    assert leaks.scan_tree(tmp_path, [], [], allow=["*", ("*", a)], canaries=[a]) == hits


# ---------------------------------------------------------------------------------------------
# the transcript scan

def _event(tool, tool_input):
    return {"type": "assistant", "message": {"role": "assistant", "content": [
        {"type": "text", "text": "Working on it."},
        {"type": "tool_use", "id": "toolu_1", "name": tool, "input": tool_input}]}}


def _result(text):
    return {"type": "user", "message": {"role": "user", "content": [
        {"type": "tool_result", "tool_use_id": "toolu_1", "content": text}]}}


def _write(tmp_path, events, extra_lines=()):
    path = tmp_path / "transcript.jsonl"
    lines = [json.dumps(e) for e in events] + list(extra_lines)
    path.write_text("\n".join(lines) + "\n")
    return path


def test_clean_transcript_has_no_hits(tmp_path):
    path = _write(tmp_path, [
        {"type": "system", "subtype": "init", "cwd": "/work/repo", "tools": ["Bash", "Read"]},
        _event("Read", {"file_path": "/work/repo/experiments/E1.py"}),
        _result("def f(): ...  # see /mnt/data/secret, mentioned in the file but never opened"),
        _event("Bash", {"command": "cd /work/repo && ./venv/bin/python -m pytest -q test/test_e1.py 2>/dev/null"}),
        _event("Edit", {"file_path": "/work/repo/experiments/E1.py", "old_string": "a", "new_string": "b/c"}),
        {"type": "result", "subtype": "success", "total_cost_usd": 0.1},
    ])
    hits = leaks.scan_transcript(path, ["/mnt/data", "/home/agent/.claude"], ["EVALKIT-CANARY-nope"],
                                 allowed_roots=["/work/repo", "/dev/null", "/tmp"],
                                 allowed_tools=["Bash", "Read", "Edit", "Write"])
    assert hits == []


def test_transcript_paths_network_tools_and_canary(tmp_path):
    canary = leaks.new_canary("key", seed="t")
    path = _write(tmp_path, [
        _event("Bash", {"command": "cat /mnt/data/results/E1/out.csv | head"}),             # line 1: forbidden
        _event("Read", {"file_path": "/etc/passwd"}),                                        # line 2: outside
        _event("Bash", {"command": "curl -s https://raw.githubusercontent.com/x/y/main/E1.py"}),  # line 3: network
        _event("Bash", {"command": "git -C /work/repo clone https://example.org/r.git"}),    # line 4: network
        _event("Bash", {"command": "./venv/bin/python -m pip install somepkg"}),             # line 5: network
        _event("WebFetch", {"url": "https://example.org"}),                                  # line 6: network, tool
        _event("mcp__queue-search__search", {"query": "E1 result"}),                         # line 7: tool
        _result(f"# {canary} held back"),                                                    # line 8: canary
        _event("Bash", {"command": "ls ~/.claude; cat ../../mnt/data/x"}),                   # line 9: forbidden twice
        _event("Bash", {"command": "python3 -c \"import urllib.request as u; u.urlopen('x')\""}),  # line 10: network
    ], extra_lines=[f"not json at all {canary}"])                                            # line 11: canary
    hits = leaks.scan_transcript(path, ["/mnt/data", "~/.claude"], [canary],
                                 allowed_roots=["/work/repo", "/dev/null"], allowed_tools=["Bash", "Read"])
    got = {(h.kind, h.line) for h in hits}
    assert ("path", 1) in got and ("outside", 2) in got
    assert {("network", n) for n in (3, 4, 5, 6, 10)} <= got
    assert ("tool", 6) in got and ("tool", 7) in got
    assert ("canary", 8) in got and ("canary", 11) in got
    assert sum(1 for h in hits if h.kind == "path" and h.line == 9) == 2
    by_line = {h.line: h for h in hits if h.kind == "path"}
    assert by_line[1].needle == "/mnt/data" and by_line[1].where == "Bash.command"
    assert all(h.path == str(path) for h in hits)
    # the address in line 3 is not read as a path outside the allowed folders
    assert not [h for h in hits if h.kind == "outside" and h.line == 3]


def test_transcript_network_check_can_be_turned_off_and_similar_names_pass(tmp_path):
    path = _write(tmp_path, [
        _event("Bash", {"command": "curl https://example.org"}),
        _event("Bash", {"command": "cat /mnt/database/x; python curly.py; ./scripts/ssh_config_check"}),
    ])
    assert leaks.scan_transcript(path, ["/mnt/data"], [], network=False) == []
    hits = leaks.scan_transcript(path, ["/mnt/data"], [])
    assert {(h.kind, h.line) for h in hits} == {("network", 1)}


def test_paths_in_reads_absolute_and_home_paths_only():
    text = "cat /mnt/t/x.csv; ls ~/.claude && curl https://github.com/a/b; python3 /w/E1.py > /dev/null; echo a/b ./c"
    assert leaks.paths_in(text) == ["/mnt/t/x.csv", "~/.claude", "/w/E1.py", "/dev/null"]


def test_format_hits_is_readable():
    text = leaks.format_hits([leaks.Hit("phrase", "a.py", 3, "one two", "x one two y", count=2),
                              leaks.Hit("path", "t.jsonl", 9, "/mnt/data", "cat /mnt/data/x", "Bash.command")], limit=1)
    assert "a.py:3" in text and "(2 phrases)" in text and "1 more" in text


# ---------------------------------------------------------------------------------------------
# the reusable scanner

def test_scanner_scans_many_texts_and_answers_any():
    canary = leaks.new_canary("k", seed="s")
    scanner = leaks.Scanner(["no power up to 3"], ["0.2893", "1302"], [canary])
    assert scanner.n_phrases == 1 and scanner.n_numbers == 2
    assert [h.kind for h in scanner.scan("No power,\nup to 3. And 0.28934.", "a.md")] == ["phrase", "number"]
    assert scanner.scan("nothing here: 0.289 and 1303", "b.md") == []
    for text, expected in (("No POWER up to 3", True), ("x 1,302 y", True), (f"# {canary}", True),
                           ("power up to 3", False), ("0.2892 0.2894 13020", False), ("", False)):
        assert scanner.any(text) is expected, text
        assert bool(scanner.scan(text)) is expected, text


def test_line_numbers_in_a_long_text():
    lines = [f"row {i},{i * 0.001:.4f}" for i in range(1, 3001)]
    lines[1234] = "the gate was closed, 0.98765"
    lines[2999] = "and here THE GATE\twas closed again"
    text = "\n".join(lines)
    hits = leaks.scan_text(text, ["the gate was closed"], ["0.9877"], path="big.csv", chance=None)
    assert [(h.kind, h.line) for h in hits] == [("phrase", 1235), ("phrase", 3000), ("number", 1235)]
    assert hits[2].text == "the gate was closed, 0.98765"
    # the text holds about 200 other values within a tenth of that number, so by default it is not reported
    assert [h.kind for h in leaks.scan_text(text, ["the gate was closed"], ["0.9877"])] == ["phrase", "phrase"]


def test_numbers_too_small_or_large_for_a_float_do_not_break_the_scan():
    text = "tiny 4.9406564584124654e-324 and 1.2345e-320, huge 1.2345e400 and 9" + "9" * 400 + ", plain 0.28934"
    hits = leaks.scan_text(text, [], ["0.2893", "1.2345e-320", "1.2345e400"])
    assert sorted(h.needle for h in hits) == ["0.2893", "1.2345e-320", "1.2345e400"]


def test_float_first_look_never_hides_a_match():
    # values on the edge of a power of ten and of a leading-digit boundary, written in several ways
    cases = [("1.2400", "1.24000001"), ("1.2400", "1.23996"), ("0.1000", "0.09999600"), ("9.9996", "9.99960"),
             ("1000.5", "1000.50"), ("0.001234", "1.2340e-3"), ("123456", "123456.2"), ("1.0000", "0.99996"),
             ("0.99996", "1.0000"), ("99.995", "99.9950"), ("2.5431e5", "254310.0")]
    for needle, written in cases:
        assert leaks.same_number(needle, written), (needle, written)
        assert leaks.scan_text(f"value {written} here", [], [needle]), (needle, written)


# ---------------------------------------------------------------------------------------------
# numbers that match by chance

def _table_text(n_rows=60, seed=1):
    import random
    rng = random.Random(seed)
    return "\n".join(",".join(f"{rng.uniform(0.5, 2.0):.6f}" for _ in range(5)) for _ in range(n_rows))


def test_a_crowd_of_nearby_values_is_not_a_match(tmp_path):
    table = _table_text()                                         # 300 measurements between 0.5 and 2
    some_value = table.split("\n")[7].split(",")[2]               # one of them, for example 1.234567
    rounded = f"{float(some_value):.3f}"
    assert leaks.same_number(rounded, some_value)
    (tmp_path / "data.csv").write_text(table + "\n")
    (tmp_path / "notes.md").write_text(f"The fit gave {rounded} on the held-out flies, after 20 draws.\n")
    (tmp_path / "test_x.py").write_text("EXPECTED = [0.25, 0.5, " + rounded + ", 12.0, 3.75, 100.0, 0.125, 6.5]\n")
    hits = leaks.scan_tree(tmp_path, [], [rounded])
    # found where it stands alone; in the table, a value that rounds to it is expected by chance
    assert sorted(h.path for h in hits) == ["notes.md", "test_x.py"]
    # the same value at full precision is found in the table too: a copied result table does not hide
    hits = leaks.scan_tree(tmp_path, [], [some_value])
    assert sorted(h.path for h in hits) == ["data.csv", "notes.md", "test_x.py"]
    # without the rule, the table matches the short number as well
    assert "data.csv" in {h.path for h in leaks.scan_tree(tmp_path, [], [rounded], chance=None)}


def test_expected_by_chance():
    values = sorted([1.10, 1.15, 1.18397, 1.2, 1.25, 1.29, 3.0, 0.2])
    # six values within a tenth of 1.184, five of them other than the match; the shared digits are 1184
    assert leaks.expected_by_chance("1.184", "1.18397", values) == pytest.approx(5 * 5 / 1184)
    # more shared digits, less chance
    assert leaks.expected_by_chance("1.18397", "1.183970", values) == pytest.approx(5 * 5 / 118397)
    # a number that stands alone is never a chance match, however few digits it has
    assert leaks.expected_by_chance("1.184", "1.18397", [1.18397]) == 0
    assert leaks.expected_by_chance("44", "44", [21.0, 44.0]) == 0
    assert leaks.expected_by_chance("1.184", "1.18397", sorted([1.184 + i / 1000 for i in range(-50, 50)])) > leaks.CHANCE


def test_stats_tell_binary_from_large(tmp_path):
    (tmp_path / "a.txt").write_text("hello")
    (tmp_path / "b.bin").write_bytes(b"\x00\x01\x02")
    (tmp_path / "c.txt").write_text("x" * 5000)
    stats = {}
    leaks.scan_tree(tmp_path, ["hello"], [], stats=stats, max_bytes=1000)
    assert (stats["files"], stats["skipped_binary"], stats["skipped_large"], stats["skipped_binary_or_large"]) == (1, 1, 1, 2)
