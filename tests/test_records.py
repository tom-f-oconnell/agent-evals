import json
import multiprocessing
import os

import pytest

from evalkit import records
from evalkit.records import RunRecord


def rec(**kw):
    base = dict(eval="bugfix", task_id="t1", model="claude-sonnet-5-6")
    base.update(kw)
    return RunRecord(**base)


def test_defaults_and_field_order():
    r = rec()
    assert r.setup == "" and r.effort is None and r.repeat == 0 and r.status == "ok"
    assert r.reward is None and r.scores == {} and r.extra == {}
    assert r.tokens == {"input": 0, "cache_write": 0, "cache_read": 0, "output": 0}
    assert r.started_at.endswith("Z")
    assert list(r.to_dict()) == [
        "eval", "task_id", "model", "setup", "effort", "repeat", "status", "reward", "scores", "tokens",
        "cost_usd", "cost_reported_usd", "wall_s", "agent_version", "started_at", "transcript", "extra",
    ]


@pytest.mark.parametrize("bad", [
    dict(eval="toy"),
    dict(task_id=""),
    dict(model=None),
    dict(status="done"),
    dict(reward=1.5),
    dict(reward=float("nan")),
    dict(repeat=-1),
    dict(repeat=1.0),
    dict(tokens={"input": -1}),
    dict(tokens={"inptu": 3}),
    dict(tokens={"cache_write": 5, "cache_write_1h": 6}),
    dict(cost_usd=-0.1),
    dict(scores=[1]),
    dict(extra="x"),
])
def test_bad_values_fail_when_the_record_is_made(bad):
    with pytest.raises(ValueError):
        rec(**bad)


def test_reward_becomes_a_float_and_tokens_are_filled_in():
    r = rec(reward=True, tokens={"output": 7.0, "cache_write": 10, "cache_write_1h": 4})
    assert r.reward == 1.0 and isinstance(r.reward, float)
    assert r.tokens == {"input": 0, "cache_write": 10, "cache_read": 0, "output": 7, "cache_write_1h": 4}


def test_key_names_the_run():
    assert rec(setup="vector", effort="medium", repeat=2).key() == (
        "bugfix", "t1", "claude-sonnet-5-6", "vector", "medium", 2)


def test_write_then_read_round_trip(tmp_path):
    path = tmp_path / "deep" / "runs.jsonl"
    a = rec(reward=1, tokens={"input": 5, "output": 2}, cost_usd=0.25, extra={"note": "caf\u00e9"})
    b = rec(task_id="t2", status="timeout", reward=0, transcript=tmp_path / "t.jsonl")
    records.write(path, a)
    records.write(path, [b])
    back = records.read(path)
    assert back == [a, b]
    lines = path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2 and all(json.loads(line) for line in lines)
    assert "caf\u00e9" in lines[0]


def test_read_takes_files_folders_and_patterns(tmp_path):
    records.write(tmp_path / "a" / "one.jsonl", rec(task_id="a"))
    records.write(tmp_path / "a" / "two.jsonl", rec(task_id="b"))
    records.write(tmp_path / "b.jsonl", rec(task_id="c"))
    assert [r.task_id for r in records.read(tmp_path)] == ["a", "b", "c"]
    assert [r.task_id for r in records.read([tmp_path / "b.jsonl", tmp_path / "a"])] == ["c", "a", "b"]
    assert [r.task_id for r in records.read(str(tmp_path / "a" / "*.jsonl"))] == ["a", "b"]
    with pytest.raises(FileNotFoundError):
        records.read(tmp_path / "missing.jsonl")


def test_read_names_the_file_and_line_of_a_bad_record(tmp_path):
    path = tmp_path / "runs.jsonl"
    records.write(path, rec())
    with open(path, "a") as fh:
        fh.write("\n")  # blank lines are fine
        fh.write(json.dumps({"eval": "bugfix", "task_id": "x", "model": "m", "status": "nope"}) + "\n")
    with pytest.raises(ValueError, match=r"runs\.jsonl, line 3"):
        records.read(path)


def test_old_lines_and_unknown_keys_stay_readable():
    r = RunRecord.from_dict({"eval": "search", "task_id": "q1", "model": "stub", "later_field": 3, "extra": {"a": 1}})
    assert r.extra == {"a": 1, "later_field": 3} and r.repeat == 0


def test_a_cut_off_last_line_does_not_swallow_the_next_record(tmp_path):
    path = tmp_path / "runs.jsonl"
    records.write(path, rec())
    with open(path, "a") as fh:
        fh.write('{"eval": "bugfix", "task_id"')  # a writer died here
    records.write(path, rec(task_id="t2"))
    lines = path.read_text().splitlines()
    assert len(lines) == 3 and json.loads(lines[2])["task_id"] == "t2"


def test_dry_run_records_are_never_written(tmp_path):
    with pytest.raises(ValueError, match="dry run"):
        records.write(tmp_path / "runs.jsonl", rec(extra={"dry_run": True}))
    assert not (tmp_path / "runs.jsonl").exists()


def test_append_new_skips_what_is_already_there(tmp_path):
    path = tmp_path / "runs.jsonl"
    first = [rec(task_id="a"), rec(task_id="b")]
    assert records.append_new(path, first) == first
    again = records.append_new(path, first + [rec(task_id="c")])
    assert [r.task_id for r in again] == ["c"]
    assert records.append_new(path, first) == []
    assert [r.task_id for r in records.read(path)] == ["a", "b", "c"]
    assert records.duplicates(records.read(path)) == []
    records.write(path, rec(task_id="a"))
    assert records.duplicates(records.read(path)) == [("bugfix", "a", "claude-sonnet-5-6", "", None, 0)]


def test_usage_from_the_api_becomes_tokens():
    usage = {
        "input_tokens": 12, "output_tokens": 34,
        "cache_creation_input_tokens": 100, "cache_read_input_tokens": 900,
        "cache_creation": {"ephemeral_5m_input_tokens": 60, "ephemeral_1h_input_tokens": 40},
        "service_tier": "standard",
    }
    assert records.tokens_from_usage(usage) == {
        "input": 12, "cache_write": 100, "cache_read": 900, "output": 34, "cache_write_1h": 40}
    assert records.tokens_from_usage({"input_tokens": None}) == records.token_counts()
    assert records.add_tokens({"input": 1}, {"input": 2, "output": 5, "cache_write": 3, "cache_write_1h": 3}) == {
        "input": 3, "cache_write": 3, "cache_read": 0, "output": 5, "cache_write_1h": 3}


def _writer(args):
    path, worker = args
    for i in range(50):
        records.write(path, RunRecord(eval="search", task_id=f"w{worker}-{i}", model="stub", extra={"pad": "x" * 2000}))


def test_several_processes_can_append_to_one_file(tmp_path):
    path = str(tmp_path / "runs.jsonl")
    with multiprocessing.get_context("fork").Pool(4) as pool:
        pool.map(_writer, [(path, w) for w in range(4)])
    back = records.read(path)
    assert len(back) == 200 and len({r.task_id for r in back}) == 200
