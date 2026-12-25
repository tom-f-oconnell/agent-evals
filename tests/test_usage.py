"""The file of what runs on a plan used, and what it says about the week."""
import threading

import pytest

from evalkit import limits, usage


def line(used, price, model="claude-opus-5-6", status="ok", resets=1000.0, run="r"):
    return {"run": run, "model": model, "status": status, "tokens": {"output": 10}, "list_price_usd": price,
            "used": {} if used is None else {"seven_day": used, "five_hour": 0.5}, "resets": {"seven_day": resets, "five_hour": 500.0}}


def test_an_entry_holds_what_the_limits_said(tmp_path):
    state = limits.LimitState(used={"five_hour": 0.12, "seven_day": 0.34}, resets={"seven_day": 99.0}, paid_usage=True)
    got = usage.entry("run-1", "claude-haiku-5-5", "ok", tokens={"output": 7}, list_price_usd=0.5, wall_s=3.0, limit=state,
                      token_was_in_files=2, step="stage2")
    assert got["used"] == {"five_hour": 0.12, "seven_day": 0.34} and got["resets"] == {"seven_day": 99.0} and got["paid_usage"]
    assert got["step"] == "stage2" and got["token_was_in_files"] == 2 and got["at"].endswith("Z")
    bare = usage.entry("run-2", "m", "error")
    assert bare["tokens"] is None and bare["used"] == {} and bare["paid_usage"] is False
    path = tmp_path / "deep" / "usage.jsonl"
    usage.note(path, got)
    usage.note(path, bare)
    assert [x["run"] for x in usage.read(path)] == ["run-1", "run-2"] and usage.read(tmp_path / "none") == []


def test_many_threads_write_whole_lines(tmp_path):
    path = tmp_path / "usage.jsonl"
    threads = [threading.Thread(target=lambda n=n: [usage.note(path, usage.entry(f"r{n}-{i}", "m", "ok")) for i in range(50)])
               for n in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len({x["run"] for x in usage.read(path)}) == 200


def test_what_the_week_is_worth():
    rate = usage.weekly_rate([line(0.10, 5.0), line(0.12, 4.0), line(0.14, 6.0)])
    assert rate["share"] == pytest.approx(0.04) and rate["price"] == 10.0 and rate["whole_week"] == pytest.approx(250)
    assert rate["used"] == 0.14 and rate["resets"] == 1000.0
    assert usage.weekly_rate([line(0.1, 5.0)]) is None and usage.weekly_rate([line(None, 5.0), line(None, 1.0)]) is None
    # a share that hardly moved says nothing about the week
    assert usage.weekly_rate([line(0.100, 5.0), line(0.101, 4.0)])["whole_week"] is None
    # after the week began again, only the new week's readings count
    fresh = usage.weekly_rate([line(0.90, 5.0), line(0.02, 4.0, resets=700000.0), line(0.04, 6.0, resets=700000.0)])
    assert fresh["share"] == pytest.approx(0.02) and fresh["price"] == 6.0


def test_the_table_and_the_sentences():
    lines = [line(0.10, 5.0, run="a"), line(0.12, 3.0, run="b"), line(0.13, 0.5, "claude-haiku-5-5", run="c"),
             line(0.14, 0.2, status="limited", run="d"), {"run": "e", "model": "claude-opus-5-6", "status": "error", "tokens": None}]
    text = usage.table(lines, {"claude-opus-5-6": 10, "claude-fable-5-2": 4}, name=lambda m: m.replace("claude-", ""))
    assert "| opus-5-6 | 3 | $8.20 | $2.73 | 10 | 10 | $27.33 |" in text       # the limited run used tokens too; the error did not
    assert "| haiku-5-5 | 1 | $0.500 | $0.500 | 10 | 0 | $0.000 |" in text
    assert "| fable-5-2 | 0 | n/a | n/a | n/a | 4 | n/a |" in text             # nothing measured yet for a model that is still to run
    by_step = usage.table([dict(x, step="judge") for x in lines], by=lambda x: (x["step"], x["model"]), title="step, model",
                          name=lambda k: ", ".join(k))
    assert "| step, model |" in by_step and "| judge, claude-opus-5-6 | 3 |" in by_step
    # without a count of what is left, the table says nothing about it
    assert "runs left" in text and "runs left" not in by_step and "| judge, claude-opus-5-6 | 3 | $8.20 | $2.73 | 10 |\n" in by_step + "\n"
    said = usage.summary(lines)
    assert "1 run(s) were cut short by a usage limit" in said and "never counted as failures" in said
    assert "The week's usage stands at 14% and resets" in said and "The five hours stand at 50%" in said
    assert "4% of the week went with about $3.70 at list prices" in said and "roughly $92.50" in said   # the runs after the first reading
    assert usage.summary([]) == "No runs on the plan yet."
    assert "No reading of the week's usage" in usage.summary([line(None, 1.0)])
    one = usage.summary([line(0.3, 1.0)])
    assert "stands at 30%" in one and "is worth" not in one                    # one reading says where it stands, not what it is worth
    assert "WARNING: 1 run(s) say they went on past the plan's limit on paid usage credits" in usage.summary([dict(line(0.3, 1.0), paid_usage=True)])


def test_a_stop_time():
    assert usage.parse_until("2026-12-27T15:30Z") == usage.parse_until("2026-12-27T10:30-05:00") == usage.parse_until("2026-12-27 15:30")
    assert usage.parse_until(None) is None and usage.parse_until("") is None
    with pytest.raises(ValueError, match="2026-12-27T15:30Z, not 'Sunday'"):
        usage.parse_until("Sunday")


def test_the_notes_are_the_sentences_without_the_table():
    said = usage.notes([line(0.10, 5.0), line(0.14, 2.0, status="limited")])
    assert len(said) == 3 and said[0].startswith("1 run(s) were cut short") and "stands at 14%" in said[1] and "roughly $50.00" in said[2]
    assert usage.notes([line(None, 1.0)]) == ["No reading of the week's usage in the transcripts yet. Look at the usage page of your account."]
