"""report.py: the tables say what the records hold."""
import pytest

from evalkit import report, stats
from evalkit.records import RunRecord


def rec(model, task, reward, repeat=0, setup="", status="ok", cost=None, wall=None, tokens=None):
    return RunRecord(eval="bugfix", task_id=task, model=model, setup=setup, repeat=repeat, reward=reward, status=status,
                     cost_usd=cost, wall_s=wall, tokens=tokens or {})


def cells(text, row):
    """The cells of one row of a Markdown table (row 0 is the first row under the header)."""
    line = text.split("\n")[2 + row]
    return [c.strip() for c in line.strip("|").split("|")]


def test_table_layout_and_escaping():
    text = report.table(["name", "n"], [["a|b", 1], ["two\nlines", 22]])
    assert text.split("\n") == ["| name | n |", "|---|---:|", "| a\\|b | 1 |", "| two lines | 22 |"]
    assert report.table(["a", "b"], [], align="rl").split("\n")[1] == "|---:|---|"
    with pytest.raises(ValueError):
        report.table(["a", "b"], [[1]])
    with pytest.raises(ValueError):
        report.table(["a", "b"], [], align="l")


def test_number_formats():
    assert report.num(0.12345) == "0.123" and report.num(None) == "n/a" and report.num(float("nan")) == "n/a"
    assert report.interval(-0.1, 0.25, 2) == "-0.10 to 0.25"
    assert report.pvalue(0.125) == "0.125" and report.pvalue(0.0391) == "0.039" and report.pvalue(0.00039) == "0.0004"
    assert report.pvalue(0.00001) == "<0.0001" and report.pvalue(None) == "n/a" and report.pvalue(1.0) == "1.000"
    assert report.usd(12.5) == "$12.50" and report.usd(0.0131) == "$0.013" and report.usd(None) == "n/a"
    assert report.label(("opus", "")) == "opus, (none)" and report.label("x") == "x"


def test_model_table_by_hand():
    records = [
        # model a: t1 passes twice, t2 passes once of two (a mixed task), 3 points for $6, 300 seconds, 12k tokens
        rec("a", "t1", 1, 0, cost=1.0, wall=60, tokens={"input": 1000, "output": 2000}),
        rec("a", "t1", 1, 1, cost=1.0, wall=60, tokens={"input": 1000, "output": 2000}),
        rec("a", "t2", 1, 0, cost=2.0, wall=90, tokens={"input": 1000, "output": 2000}),
        rec("a", "t2", 0, 1, cost=2.0, wall=90, tokens={"cache_read": 1000, "output": 2000}, status="timeout"),
        # model b: one task, one run that could not be scored
        rec("b", "t1", 0, 0),
        rec("b", "t2", None, 0, status="error"),
    ]
    text = report.model_table(records, n=500)
    header = [c.strip() for c in text.split("\n")[0].strip("|").split("|")]
    assert header[:8] == ["model", "tasks", "runs", "not scored", "mean reward", "95% interval", "not ok", "mixed"]
    a, b = cells(text, 0), cells(text, 1)
    # a: mean of task means (1 + 0.5) / 2; $6 over 3 points; 12k tokens over 3 points; 5 minutes over 3 points
    assert a[:5] == ["a", "2", "4", "0", "0.750"]
    assert a[6:] == ["1 timeout", "1 of 2", "$6.00", "$2.00", "4.0", "1.7"]
    assert b[:5] == ["b", "1", "1", "1", "0.000"]
    assert b[6:] == ["1 error", "n/a", "n/a", "n/a", "n/a", "n/a"]
    low, high = (float(x) for x in a[5].split(" to "))
    assert low <= 0.75 <= high


def test_model_table_by_setup_and_order():
    records = [rec("m", "q1", 1, setup="search"), rec("m", "q1", 0, setup="grep"), rec("m", "q2", 1, setup="grep")]
    text = report.model_table(records, by="setup", n=200, order=["grep", "search"])
    assert cells(text, 0)[0] == "grep" and cells(text, 1)[0] == "search"
    assert text.startswith("| setup |")
    both = report.model_table(records, by=("model", "setup"), n=200)
    assert cells(both, 0)[0] == "m, search"


def test_comparisons_by_hand():
    a = [rec("a", f"t{i}", 1) for i in range(8)]
    b = [rec("b", f"t{i}", int(i < 2)) for i in range(8)]
    c = [rec("c", f"t{i}", 1) for i in range(8)]
    text = report.comparisons(a + b + c, [("a", "b"), ("a", "c")], n=500)
    first, second = cells(text, 0), cells(text, 1)
    # a passes all 8, b passes 2: difference 0.75 on 8 tasks, 6 tasks only a: sign-flip p = 2 / 2**6
    assert first[:6] == ["a", "b", "8", "1.000", "0.250", "0.750"]
    assert first[7] == "6 / 0 / 2"
    assert first[8] == report.pvalue(stats.mcnemar_exact(6, 0)) == "0.031"
    assert first[9] == "0.062"                       # Holm over two comparisons doubles the smaller p
    assert second[5] == "0.000" and second[8] == "1.000" and second[9] == "1.000"
    assert "Holm's correction covers the 2 comparisons" in text
    assert "\n\n" not in report.comparisons(a + b, [("a", "b")], n=200, notes=False)


def test_comparisons_with_no_common_task():
    text = report.comparisons([rec("a", "t1", 1), rec("b", "t2", 1)], [("a", "b")], n=100)
    assert cells(text, 0)[2] == "0" and cells(text, 0)[8] == "n/a" and cells(text, 0)[9] == "n/a"


def test_mcnemar_table_by_hand():
    words = [rec("x", f"q{i}", int(i < 7), setup="words") for i in range(15)]
    meaning = [rec("x", f"q{i}", int(1 <= i < 13), setup="meaning") for i in range(15)]
    text = report.mcnemar_table(words + meaning, [("meaning", "words")], by="setup")
    assert cells(text, 0) == ["meaning", "words", "15", "6", "6", "1", "2", "0.125", "0.125"]


def test_ratio_table_by_hand():
    a = [rec("a", f"t{i}", 1, cost=c) for i, c in enumerate([2.0, 4.0, 8.0])]
    b = [rec("b", f"t{i}", 1, cost=1.0) for i in range(3)]
    text = report.ratio_table(a + b, [("a", "b")], n=500)
    row = cells(text, 0)
    assert row[:5] == ["a", "b", "3", "0", "4.00"] and row[6] == "0.250"


def test_rerun_table_by_hand():
    records = [rec("a", t, r, i) for t, rs in {"t1": [1, 1, 1], "t2": [1, 0, 1], "t3": [0, 1, 0]}.items() for i, r in enumerate(rs)]
    row = cells(report.rerun_table(records), 0)
    assert row == ["a", "3", "3", "2, 2, 2 (of 3)", "2 of 3", "0.44", "0.47"]


def test_rate_table():
    text = report.rate_table([("words", 18, 26), ("meaning", 11, 26), ("none", 0, 0)], what="in the first 5")
    assert cells(text, 0) == ["words", "18 of 26", "0.69", "0.50 to 0.83"]
    assert cells(text, 2) == ["none", "0 of 0", "n/a", "n/a"]


def test_reports_refuse_a_run_that_is_there_twice():
    records = [rec("a", "t1", 1), rec("a", "t1", 0)]
    for make in (lambda: report.model_table(records), lambda: report.comparisons(records, [("a", "a")]),
                 lambda: report.rerun_table(records)):
        with pytest.raises(ValueError, match="more than once"):
            make()
    assert report.duplicates(records) == [("bugfix", "t1", "a", "", None, 0)]


def test_tables_take_plain_dicts_too():
    records = [dict(task_id="t1", model="a", reward=1.0), dict(task_id="t2", model="a", reward=0.0)]
    assert cells(report.model_table(records, n=100), 0)[:5] == ["a", "2", "2", "0", "0.500"]
