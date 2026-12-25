"""The stand-in for the model API, asked the way the real program asks."""
import json
import urllib.error
import urllib.request

from evalkit import standin

TOOLS = [{"name": "Bash"}]
FIRST = [{"role": "user", "content": "fix it"}]
LATER = FIRST + [{"role": "assistant", "content": "x"}, {"role": "user", "content": "y"}]


def ask(server, messages, model="m", tools=TOOLS, path="/v1/messages?beta=true"):
    request = urllib.request.Request(f"http://127.0.0.1:{server.port}{path}", method="POST",
                                     data=json.dumps({"model": model, "messages": messages, "tools": tools}).encode(),
                                     headers={"authorization": "Bearer made-up"})
    with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(request, timeout=10) as reply:
        return reply.status, reply.read().decode(), dict(reply.headers)


def test_it_asks_for_the_command_and_then_finishes():
    with standin.StandIn(command="ls -l") as server:
        first, last = ask(server, FIRST)[1], ask(server, LATER)[1]
        assert "tool_use" in first and "ls -l" in first
        assert "end_turn" in last and "tool_use" not in last
        assert [r["signed_with"] for r in server.requests] == [["authorization"]] * 2


def test_a_request_without_tools_gets_words():
    with standin.StandIn(command="ls -l") as server:
        assert "end_turn" in ask(server, FIRST, tools=[])[1]


def test_the_limit_cuts_one_session_of_one_model():
    with standin.StandIn(limit_first=("m", "five_hour", 60)) as server:
        assert ask(server, FIRST)[0] == 200
        assert ask(server, LATER, model="other")[0] == 200
        try:
            ask(server, LATER)
            raise AssertionError("no limit")
        except urllib.error.HTTPError as e:
            assert e.code == 429
            assert e.headers["anthropic-ratelimit-unified-representative-claim"] == "five_hour"
        assert ask(server, LATER)[0] == 200


def test_no_token_is_kept():
    with standin.StandIn() as server:
        ask(server, FIRST)
        assert "made-up" not in json.dumps(server.requests)


def test_other_addresses_are_not_found():
    with standin.StandIn() as server:
        try:
            ask(server, FIRST, path="/v1/other")
            raise AssertionError("answered")
        except urllib.error.HTTPError as e:
            assert e.code == 404
