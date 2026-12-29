import io
import json
import os
import stat
import sys
import textwrap

import pytest

from evalkit import agents, pricing, records
from evalkit.agents import ClaudeCodeAgent, Ledger, SpendRefused, StubAgent

WHO = dict(eval="bugfix", task_id="t1", repeat=0)

FAKE_CLAUDE = textwrap.dedent('''\
    #!{python}
    """A stand-in for the claude program. It prints what the real one prints, and calls nothing."""
    import json, os, sys, time
    args = sys.argv[1:]
    if args == ["--version"]:
        print("9.9.9 (Claude Code)")
        sys.exit(0)
    prompt = sys.stdin.read()
    model = args[args.index("--model") + 1]
    mode = os.environ.get("FAKE_MODE", "success")
    with open(os.environ["FAKE_LOG"], "a") as fh:
        fh.write(json.dumps({{"args": args, "prompt": prompt, "cwd": os.getcwd()}}) + "\\n")
    def emit(obj):
        print(json.dumps(obj), flush=True)
    emit({{"type": "system", "subtype": "init", "model": model, "claude_code_version": "9.9.9", "session_id": "s1"}})
    usage = {{"input_tokens": 100, "output_tokens": 5, "cache_creation_input_tokens": 2000, "cache_read_input_tokens": 30000}}
    big = {{"input_tokens": 50, "output_tokens": 40, "cache_creation_input_tokens": 1000, "cache_read_input_tokens": 120000}}
    # one response arrives as two lines with the same id, as the real program sends them
    emit({{"type": "assistant", "message": {{"id": "m1", "model": model, "usage": usage,
          "content": [{{"type": "text", "text": "Looking."}}]}}}})
    emit({{"type": "assistant", "message": {{"id": "m1", "model": model, "usage": dict(usage, output_tokens=60),
          "content": [{{"type": "tool_use", "name": "Edit", "id": "tu1", "input": {{}}}}]}}}})
    if mode == "hang":
        time.sleep(60)
    if mode == "crash":
        sys.stderr.write("boom\\n")
        sys.exit(3)
    final = "Which file do you mean?" if mode == "question" else "Fixed it."
    emit({{"type": "assistant", "message": {{"id": "m2", "model": model, "usage": big,
          "content": [{{"type": "text", "text": final}}]}}}})
    with open("touched.txt", "w") as fh:
        fh.write(prompt)
    subtype = {{"turns": "error_max_turns", "budget": "error_max_budget_usd"}}.get(mode, "success")
    emit({{"type": "result", "subtype": subtype, "is_error": subtype != "success", "num_turns": 2, "duration_ms": 1234,
          "result": final if subtype == "success" else None, "session_id": "s1", "total_cost_usd": 0.5,
          "modelUsage": {{model: {{"inputTokens": 150, "outputTokens": 100, "cacheReadInputTokens": 150000,
                                  "cacheCreationInputTokens": 3000, "costUSD": 0.5}}}},
          "permission_denials": []}})
''')


@pytest.fixture
def fake(tmp_path, monkeypatch):
    path = tmp_path / "bin" / "claude"
    path.parent.mkdir()
    path.write_text(FAKE_CLAUDE.format(python=sys.executable))
    path.chmod(path.stat().st_mode | stat.S_IEXEC)
    log = tmp_path / "calls.jsonl"
    monkeypatch.setenv("FAKE_LOG", str(log))
    monkeypatch.delenv("FAKE_MODE", raising=False)
    work = tmp_path / "work"
    work.mkdir()

    class Fake:
        binary = str(path)
        workdir = work

        @staticmethod
        def calls():
            return [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []

    return Fake


def go(fake, **kw):
    agent = kw.pop("agent", None) or ClaudeCodeAgent(binary=fake.binary)
    args = dict(model="claude-sonnet-5-6", effort="medium", max_usd=2.0, timeout_s=30, spend=True, **WHO)
    args.update(kw)
    return agents.run(agent, "Fix the bug.", fake.workdir, **args)


# ---- the spend gate


def test_default_is_a_dry_run_that_starts_nothing(fake, tmp_path):
    out = io.StringIO()
    rec = go(fake, spend=False, out=out, expect_tokens={"cache_read": 600_000, "cache_write": 60_000, "output": 10_000})
    assert fake.calls() == [] and not (fake.workdir / "touched.txt").exists()
    assert rec.extra["dry_run"] is True and rec.reward is None and rec.cost_usd is None
    assert rec.extra["estimate_usd"] == pytest.approx(0.31)
    text = out.getvalue()
    assert "DRY RUN" in text and "--max-budget-usd 2" in text and "$0.31" in text and "--spend" in text
    with pytest.raises(ValueError, match="dry run"):
        records.write(tmp_path / "runs.jsonl", rec)


@pytest.mark.parametrize("cap", [None, 0, -1, True, "5"])
def test_spend_needs_a_dollar_cap(fake, cap):
    with pytest.raises(SpendRefused, match="max-usd"):
        go(fake, max_usd=cap)
    assert fake.calls() == []


def test_run_needs_to_know_which_run_it_is(fake):
    agent = ClaudeCodeAgent(binary=fake.binary)
    with pytest.raises(TypeError, match="eval and task_id"):
        agents.run(agent, "p", fake.workdir, model="sonnet", effort=None, max_usd=1, timeout_s=5)
    with pytest.raises(TypeError, match="does not know"):
        go(fake, tsak_id="typo")


# ---- the Claude Code command


def test_command_has_the_flags_that_limit_a_run():
    agent = ClaudeCodeAgent(max_turns=60, permission_mode="bypassPermissions", append_system_prompt="Be brief.")
    cmd = agent.command(model="claude-opus-5-6", effort="high", max_usd=3)
    assert cmd[:5] == ["claude", "--print", "--output-format", "stream-json", "--verbose"]
    joined = " ".join(cmd)
    for part in ("--model claude-opus-5-6", "--bare", "--effort high", "--max-budget-usd 3", "--max-turns 60",
                 "--permission-mode bypassPermissions", "--disallowedTools WebSearch,WebFetch"):
        assert part in joined
    assert "Fix" not in joined  # the prompt is never on the command line
    with pytest.raises(ValueError):
        agent.command(model="m", effort="extreme", max_usd=1)
    plain = ClaudeCodeAgent(bare=False, disallowed_tools=()).command(model="m", effort=None, max_usd=None)
    assert "--bare" not in plain and "--effort" not in plain and "--max-budget-usd" not in plain


def test_version_reads_the_program_and_missing_program_gives_none(fake):
    assert ClaudeCodeAgent(binary=fake.binary).version() == "9.9.9"
    assert ClaudeCodeAgent(binary="/nonexistent/claude").version() is None


# ---- real runs against the stand-in program


def test_a_paid_run_gives_a_full_record(fake, tmp_path):
    transcript = tmp_path / "logs" / "t1.jsonl"
    rec = go(fake, transcript=transcript, setup="s", extra={"note": 1})
    call = fake.calls()[0]
    assert call["prompt"] == "Fix the bug." and os.path.samefile(call["cwd"], fake.workdir)
    assert (fake.workdir / "touched.txt").read_text() == "Fix the bug."
    assert rec.key() == ("bugfix", "t1", "claude-sonnet-5-6", "s", "medium", 0)
    assert rec.status == "ok" and rec.reward is None
    assert rec.tokens == {"input": 150, "cache_write": 3000, "cache_read": 150000, "output": 100}
    assert rec.cost_usd == pytest.approx(pricing.cost_usd("claude-sonnet-5-6", rec.tokens))
    assert rec.cost_reported_usd == 0.5 and rec.agent_version == "9.9.9"
    assert rec.transcript == str(transcript) and transcript.exists()
    assert rec.extra["note"] == 1 and rec.extra["num_turns"] == 2 and rec.extra["tool_uses"] == {"Edit": 1}
    assert rec.extra["usage_source"] == "result" and rec.wall_s is not None
    records.write(tmp_path / "runs.jsonl", rec)  # a real run can be written
    assert records.read(tmp_path / "runs.jsonl") == [rec]


def test_without_a_transcript_path_nothing_is_left_behind(fake):
    rec = go(fake)
    assert rec.transcript is None and rec.status == "ok"


@pytest.mark.parametrize("mode, status, stop", [
    ("turns", "timeout", "max_turns"),
    ("budget", "budget", "max_budget_usd"),
    ("question", "ok", None),  # it edited a file first, so the closing question is not a stop to ask
    ("crash", "error", "exit code 3, no result line"),
])
def test_how_a_run_ended_becomes_the_status(fake, monkeypatch, mode, status, stop):
    monkeypatch.setenv("FAKE_MODE", mode)
    rec = go(fake)
    assert (rec.status, rec.extra["stop"]) == (status, stop)
    if mode == "crash":
        assert "boom" in rec.extra["stderr_tail"] and rec.extra["usage_source"] == "messages"
        assert rec.tokens["output"] == 60  # the largest count seen for the one response that arrived


def test_a_run_past_its_time_limit_is_stopped(fake, monkeypatch):
    monkeypatch.setenv("FAKE_MODE", "hang")
    rec = go(fake, timeout_s=1.5)
    assert rec.status == "timeout" and rec.extra["stop"] == "wall_clock"
    assert rec.wall_s < 20 and rec.tokens["cache_read"] == 30000


def test_a_program_that_is_not_there_is_an_error_and_costs_nothing(fake, tmp_path):
    ledger = Ledger(tmp_path / "ledger.jsonl", 10)
    rec = go(fake, agent=ClaudeCodeAgent(binary="/nonexistent/claude"), ledger=ledger)
    assert rec.status == "error" and rec.extra["stop"] == "did not start" and rec.cost_usd == 0.0
    assert ledger.spent() == 0 and ledger.reserved() == {} and ledger.left() == 10


def test_wrap_and_env_reach_the_process(fake, tmp_path):
    seen = {}

    def wrap(cmd, workdir, env):
        seen.update(cmd=list(cmd), workdir=workdir, flag=env.get("MY_FLAG"))
        return ["env", "WRAPPED=1", *cmd]

    rec = go(fake, agent=ClaudeCodeAgent(binary=fake.binary, wrap=wrap, env={"MY_FLAG": "yes"}))
    assert rec.status == "ok" and seen["flag"] == "yes" and seen["cmd"][0] == fake.binary


def test_haiku_long_prompts_are_charged_per_request(fake):
    rec = go(fake, model="claude-haiku-5-5")
    base = pricing.cost_usd("claude-haiku-5-5", rec.tokens)
    long_request = {"input": 50, "output": 40, "cache_write": 1000, "cache_read": 120000}
    assert rec.cost_usd == pytest.approx(base + 4 * pricing.cost_usd("claude-haiku-5-5", long_request))


def test_a_question_with_no_edit_counts_as_asked(tmp_path):
    path = tmp_path / "t.jsonl"
    lines = [
        {"type": "assistant", "message": {"id": "m1", "model": "claude-opus-5-6", "usage": {"input_tokens": 9, "output_tokens": 9},
                                          "content": [{"type": "text", "text": "Should I change the **API**?"}]}},
        {"type": "result", "subtype": "success", "is_error": False, "result": "Should I change the **API**?"},
        "not json",
    ]
    path.write_text("\n".join(x if isinstance(x, str) else json.dumps(x) for x in lines) + "\n")
    t = agents.read_claude_transcript(path)
    assert t.status == "asked" and t.ended_with_question and t.bad_lines == 1
    assert t.tokens["input"] == 9 and t.usage_source == "messages"  # the result line had no totals


def test_a_safety_filters_refusal_is_not_an_error_of_the_harness(tmp_path):
    path = tmp_path / "t.jsonl"
    said = "API Error: Haiku 5.5 can't help with this. Start a new session to continue."
    lines = [
        {"type": "system", "subtype": "model_refusal_no_fallback", "original_model": "claude-haiku-5-5", "api_refusal_category": "bio"},
        {"type": "assistant", "message": {"model": "<synthetic>", "stop_reason": "refusal", "content": [{"type": "text", "text": said}]}},
        {"type": "result", "subtype": "success", "is_error": True, "stop_reason": "refusal", "terminal_reason": "api_error", "result": said},
    ]
    path.write_text("\n".join(json.dumps(x) for x in lines) + "\n")
    t = agents.read_claude_transcript(path)
    assert (t.status, t.stop) == ("refused", "safety filter (bio)")
    path.write_text(json.dumps(lines[2]) + "\n")
    assert agents.read_claude_transcript(path).stop == "safety filter (no category given)"
    path.write_text(json.dumps({**lines[2], "stop_reason": "end_turn"}) + "\n")
    assert agents.read_claude_transcript(path).status == "error"


def test_unknown_models_in_a_transcript_are_named_not_priced(tmp_path):
    path = tmp_path / "t.jsonl"
    path.write_text(json.dumps({"type": "result", "subtype": "success", "modelUsage": {
        "claude-opus-5-6": {"inputTokens": 1_000_000}, "mystery-1": {"inputTokens": 5}}}) + "\n")
    t = agents.read_claude_transcript(path)
    cost, unpriced = agents.transcript_cost_usd(t)
    assert cost == pytest.approx(4.0) and unpriced == ["mystery-1"]
    assert t.tokens["input"] == 1_000_005


def test_one_hour_cache_writes_in_the_result_line_are_priced_as_such(tmp_path):
    path = tmp_path / "t.jsonl"
    usage = {"inputTokens": 0, "cacheCreationInputTokens": 1_000_000, "cacheCreationEphemeral5mInputTokens": 250_000,
             "cacheCreationEphemeral1hInputTokens": 750_000}
    path.write_text(json.dumps({"type": "result", "subtype": "success", "modelUsage": {"claude-opus-5-6": usage}}) + "\n")
    t = agents.read_claude_transcript(path)
    assert t.tokens["cache_write"] == 1_000_000 and t.tokens["cache_write_1h"] == 750_000
    assert agents.transcript_cost_usd(t)[0] == pytest.approx(0.25 * 5 + 0.75 * 8)


# ---- the ledger


def test_ledger_holds_runs_under_one_cap(tmp_path):
    path = tmp_path / "spend" / "ledger.jsonl"
    ledger = Ledger(path, 5.0)
    ledger.reserve("a", 3.0)
    with pytest.raises(SpendRefused, match=r"only \$2.00 of the \$5.00 cap is left"):
        ledger.reserve("b", 2.5)
    ledger.settle("a", 1.2)
    ledger.reserve("b", 2.5)
    assert ledger.spent() == pytest.approx(1.2) and ledger.reserved() == {"b": 2.5}
    assert ledger.left() == pytest.approx(1.3)
    with pytest.raises(SpendRefused, match="already reserved"):
        ledger.reserve("b", 0.1)
    ledger.release("b")
    assert ledger.left() == pytest.approx(3.8)
    # the file keeps the history, and a new session can raise the cap
    again = Ledger(path, 20.0)
    assert again.spent() == pytest.approx(1.2) and again.left() == pytest.approx(18.8)
    assert "$1.20 spent of a $20.00 cap" in again.summary()
    assert [e["what"] for e in again.entries()] == ["reserve", "settle", "reserve", "release"]


def test_a_reservation_that_was_never_settled_still_counts(tmp_path):
    ledger = Ledger(tmp_path / "ledger.jsonl", 5.0)
    ledger.reserve("died", 4.0)
    assert Ledger(tmp_path / "ledger.jsonl", 5.0).left() == pytest.approx(1.0)
    assert "held for 1 run" in ledger.summary()


@pytest.mark.parametrize("cap", [0, -3, None, True])
def test_ledger_needs_a_cap(tmp_path, cap):
    with pytest.raises(SpendRefused):
        Ledger(tmp_path / "l.jsonl", cap)


def test_runs_settle_what_they_spent_and_stop_at_the_cap(fake, tmp_path):
    ledger = Ledger(tmp_path / "ledger.jsonl", 2.6)
    first = go(fake, ledger=ledger)  # reserves 2.00, settles the larger of 0.5 reported and the recomputed cost
    assert ledger.spent() == pytest.approx(max(0.5, first.cost_usd)) and ledger.reserved() == {}
    go(fake, ledger=ledger, repeat=1)
    with pytest.raises(SpendRefused, match="Nothing was started"):
        go(fake, ledger=ledger, repeat=2)
    assert len(fake.calls()) == 2


# ---- the stub


def stub_record(agent, task_id="t1", repeat=0, model="stub-mid", workdir=".", **kw):
    return agents.run(agent, "p", workdir, model=model, effort=None, max_usd=None, timeout_s=None,
                      eval="bugfix", task_id=task_id, repeat=repeat, **kw)


def test_stub_picks_the_same_outcome_every_time_and_follows_its_rates(tmp_path):
    agent = StubAgent(outcomes={"fix": 0.6, "nothing": 0.3, "wrong": 0.1}, seed=7)
    picks = [agent.pick("stub-mid", f"t{i}", r) for i in range(400) for r in range(3)]
    assert picks == [agent.pick("stub-mid", f"t{i}", r) for i in range(400) for r in range(3)]
    share = {name: picks.count(name) / len(picks) for name in agent.outcomes}
    assert share["fix"] == pytest.approx(0.6, abs=0.05) and share["wrong"] == pytest.approx(0.1, abs=0.04)
    assert picks != [StubAgent(outcomes=agent.outcomes, seed=8).pick("stub-mid", f"t{i}", r)
                     for i in range(400) for r in range(3)]


def test_stub_runs_the_action_and_marks_its_record(tmp_path):
    def fix(workdir):
        (tmp_path / "fixed.txt").write_text(str(workdir))

    agent = StubAgent(outcomes={"fix": 1.0}, actions={"fix": fix}, price_as="claude-sonnet-5-6")
    rec = stub_record(agent, workdir=tmp_path, transcript=tmp_path / "stub.jsonl")
    assert (tmp_path / "fixed.txt").read_text() == str(tmp_path)
    assert rec.status == "ok" and rec.model == "stub-mid" and rec.agent_version == "stub"
    assert rec.extra == {"stub": True, "stub_outcome": "fix", "stub_priced_as": "claude-sonnet-5-6"}
    assert rec.cost_usd == pytest.approx(pricing.cost_usd("claude-sonnet-5-6", rec.tokens)) and rec.cost_usd > 0
    assert stub_record(agent, workdir=tmp_path).tokens == rec.tokens  # made-up usage is stable
    t = agents.read_claude_transcript(rec.transcript)  # and the transcript reads like a real one
    assert t.status == "ok" and t.tokens == rec.tokens and t.agent_version == "stub"
    assert stub_record(StubAgent(), workdir=tmp_path).cost_usd == 0.0


def test_a_stub_action_that_fails_shows_as_an_error(tmp_path):
    def broken(workdir):
        raise RuntimeError("no patch")

    rec = stub_record(StubAgent(outcomes={"fix": 1}, actions={"fix": broken}), workdir=tmp_path)
    assert rec.status == "error" and "no patch" in rec.extra["stub_error"]


def test_stub_settings_are_checked():
    with pytest.raises(ValueError):
        StubAgent(outcomes={})
    with pytest.raises(ValueError):
        StubAgent(outcomes={"a": 1}, actions={"b": print})
