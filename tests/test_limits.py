import json
import os
import sys

import pytest

from evalkit import agents, limits

DATA = os.path.join(os.path.dirname(__file__), "data")


def test_a_five_hour_limit_in_the_middle_of_a_run():
    """The file is what Claude Code 2.1.358 wrote when a stand-in for the model answered as at a limit."""
    t = agents.read_claude_transcript(os.path.join(DATA, "limit_five_hour.jsonl"))
    assert (t.status, t.stop) == ("limited", "five_hour")
    assert t.limit.scope == "all" and t.limit.resets_at > 1.7e9
    assert t.limit.used == {"five_hour": 0.12, "seven_day": 0.34}
    cost, unpriced = agents.transcript_cost_usd(t)
    assert cost > 0 and unpriced == []  # what it used before the limit is still known


def test_the_limit_of_one_model():
    t = agents.read_claude_transcript(os.path.join(DATA, "limit_fable.jsonl"))
    assert t.status == "limited" and t.limit.scope == "model" and "Fable limit" in t.limit.text


def test_a_run_that_was_not_limited():
    t = agents.read_claude_transcript(os.path.join(DATA, "plan_ok.jsonl"))
    assert t.status == "ok" and not t.limit.hit and t.limit.used["seven_day"] == 0.34


def write(path, *events):
    path.write_text("".join(json.dumps(e) + "\n" for e in events))
    return path


def test_a_rejection_that_the_run_got_past_is_not_a_hit(tmp_path):
    event = {"type": "rate_limit_event", "rate_limit_info": {"status": "rejected", "rateLimitType": "five_hour"}}
    path = write(tmp_path / "t", event, {"type": "result", "subtype": "success", "is_error": False, "result": "done"})
    assert not limits.read(path).hit


def test_requests_that_came_too_fast_are_an_error_and_not_a_limit(tmp_path):
    path = write(tmp_path / "t", {"type": "result", "subtype": "success", "is_error": True, "api_error_status": 429,
                                  "result": "API Error: 429 too many requests"})
    assert not limits.read(path).hit
    assert agents.read_claude_transcript(path).status == "error"


def test_an_answer_that_talks_about_limits_is_not_a_limit(tmp_path):
    path = write(tmp_path / "t", {"type": "result", "subtype": "success", "is_error": False,
                                  "result": "The page says: You've hit your weekly limit."})
    assert not limits.read(path).hit


def test_paid_usage_is_seen(tmp_path):
    path = write(tmp_path / "t", {"type": "rate_limit_event", "rate_limit_info": {"status": "allowed", "isUsingOverage": True}})
    assert limits.read(path).paid_usage


def test_a_missing_file_is_an_empty_state(tmp_path):
    assert not limits.read(tmp_path / "none").hit


@pytest.mark.parametrize("name", limits.BILLING_VARIABLES)
def test_a_plan_run_is_refused_when_something_else_would_pay(name):
    good = {limits.PLAN_TOKEN: "x" * 30}
    assert limits.check_plan_environment(good) == []
    problems = limits.check_plan_environment({**good, name: "something"})
    assert len(problems) == 1 and name in problems[0] and "something" not in problems[0]


def test_a_plan_run_needs_a_token():
    assert "setup-token" in limits.check_plan_environment({})[0]


def test_scrub_takes_tokens_out(tmp_path):
    token = "sk-ant-oat01-" + "A1b2C3d4" * 8
    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "log.txt").write_text(f"env: {token}\nrest")
    (tmp_path / "b.txt").write_text("nothing here, sk-ant- is only a prefix")
    other = tmp_path / "c.bin"
    other.write_bytes(b"\xff\x00 plain-secret-value-123456 \xff")
    found = limits.scrub([tmp_path], "plain-secret-value-123456")
    assert sorted(os.path.basename(p) for p in found) == ["c.bin", "log.txt"]
    assert token not in (tmp_path / "a" / "log.txt").read_text() and "rest" in (tmp_path / "a" / "log.txt").read_text()
    assert b"plain-secret" not in other.read_bytes()
    assert limits.scrub([tmp_path], token) == []


def program(path, text, code=0):
    """A stand-in for the claude program that answers ``auth status --json`` with ``text``."""
    path.write_text(f"#!{sys.executable}\nimport sys\nassert sys.argv[1:] == ['auth', 'status', '--json'], sys.argv\n"
                    f"print({text!r})\nsys.exit({code})\n")
    path.chmod(0o755)
    return str(path)


def test_the_program_is_asked_what_it_is_signed_in_with(tmp_path):
    stored = {"loggedIn": True, "authMethod": "claude.ai", "apiProvider": "firstParty", "subscriptionType": "max"}
    assert limits.auth_status(program(tmp_path / "a", json.dumps(stored))) == stored
    # it answers with exit status 1 when nobody is signed in, and the answer still counts
    assert limits.auth_status(program(tmp_path / "b", '{"loggedIn": false, "authMethod": "none"}', code=1))["loggedIn"] is False
    assert limits.auth_status(program(tmp_path / "c", "not json")) == {}
    assert limits.auth_status(program(tmp_path / "d", "[1, 2]")) == {}
    assert limits.auth_status(str(tmp_path / "no-such-program")) == {}


def test_a_sign_in_kept_on_the_machine_counts_as_much_as_the_token():
    stored = {"loggedIn": True, "authMethod": "claude.ai", "apiProvider": "firstParty"}
    assert limits.check_plan_environment({}, status=stored) == []
    assert limits.check_plan_environment({limits.PLAN_TOKEN: "x" * 30}, status={"loggedIn": True, "authMethod": "oauth_token"}) == []
    # without the status only the variables count, as before
    assert "setup-token" in limits.check_plan_environment({})[0] and limits.check_plan_environment({}, need_token=False) == []
    # a variable that bills is a problem whatever the sign-in is
    problems = limits.check_plan_environment({"ANTHROPIC_API_KEY": "k"}, status=stored)
    assert len(problems) == 1 and "unset ANTHROPIC_API_KEY" in problems[0]


@pytest.mark.parametrize("status, says", [
    ({"loggedIn": False, "authMethod": "none"}, "is not signed in on this machine"),
    ({}, "could not say whether this machine is signed in"),
    ({"loggedIn": True, "authMethod": "api_key", "apiKeySource": "apiKeyHelper"}, "signed in with 'api_key', which is not a Claude plan"),
    ({"loggedIn": True, "authMethod": "claude.ai", "apiProvider": "bedrock"}, "signed in with 'claude.ai' at 'bedrock'"),
])
def test_a_sign_in_that_is_not_a_plan_is_a_problem(status, says):
    problems = limits.check_plan_environment({}, status=status)
    assert len(problems) == 1 and says in problems[0] and "setup-token" in problems[0] and "/login" in problems[0]


def test_the_token_is_enough_when_the_program_can_not_say():
    assert limits.check_plan_environment({limits.PLAN_TOKEN: "x" * 30}, status={}) == []
    # a key from a settings file would outrank the token, and that is said
    key = {"loggedIn": True, "authMethod": "api_key"}
    assert "not a Claude plan" in limits.check_plan_environment({limits.PLAN_TOKEN: "x" * 30}, status=key)[0]


def test_a_run_that_was_stopped_while_a_limit_held_it_says_so(tmp_path):
    refused = {"type": "rate_limit_event", "rate_limit_info": {"status": "rejected", "rateLimitType": "seven_day_opus", "resetsAt": 99.0}}
    allowed = {"type": "rate_limit_event", "rate_limit_info": {"status": "allowed", "rateLimitType": "five_hour"}}
    cut_off = limits.read(write(tmp_path / "a", refused))                          # no last line: a time limit ended it
    assert cut_off.held and not cut_off.hit and (cut_off.kind, cut_off.resets_at, cut_off.scope) == ("seven_day_opus", 99.0, "model")
    assert cut_off.to_dict()["held"] is True
    other_words = limits.read(write(tmp_path / "b", refused, {"type": "result", "is_error": True, "result": "API Error: overloaded"}))
    assert other_words.held and not other_words.hit
    got_past = limits.read(write(tmp_path / "c", refused, allowed))
    assert not got_past.held and got_past.scope is None
    ended_well = limits.read(write(tmp_path / "d", refused, {"type": "result", "is_error": False, "result": "done"}))
    assert not ended_well.held and not ended_well.hit
    named = limits.read(os.path.join(DATA, "limit_five_hour.jsonl"))
    assert named.hit and not named.held                                            # a limit that the run's end names is a hit
    assert agents.read_claude_transcript(write(tmp_path / "e", refused)).status == "error"   # the status is the caller's to change
