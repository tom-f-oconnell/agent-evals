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


def test_a_longer_script_goes_call_by_call():
    calls = [("Read", {"file_path": "/a"}), ("Bash", {"command": "ls"}), ("Grep", {"pattern": "x"})]
    tools = [{"name": "Read"}, {"name": "Bash"}]
    turn = [{"role": "assistant", "content": [{"type": "tool_use"}]}, {"role": "user", "content": "result"}]
    with standin.StandIn(calls=calls) as server:
        first, second = ask(server, FIRST, tools=tools)[1], ask(server, FIRST + turn, tools=tools)[1]
        assert '"name": "Read"' in first and "/a" in first and '"name": "Bash"' in second
        # the third call names a tool that the session does not have, so the script ends there
        assert "end_turn" in ask(server, FIRST + turn + turn, tools=tools)[1]
        assert [r["messages"] for r in server.requests] == [1, 3, 5]


def test_watched_strings_and_what_a_request_asks_the_api_for_are_noted():
    with standin.StandIn(watch=("planted-mark", "never-there")) as server:
        ask(server, [{"role": "user", "content": "it holds planted-mark, said the file"}])
        ask(server, FIRST, tools=TOOLS + [{"type": "web_search_20250305", "name": "web_search"}])
        first, second = server.requests
        assert first["watched"] == ["planted-mark"] and second["watched"] == []
        assert first["server_tools"] == [] and second["server_tools"] == ["web_search"]
        assert first["mcp_servers"] == 0 and first["path"] == "/v1/messages?beta=true"


def test_requests_that_are_not_for_the_model_are_listed():
    with standin.StandIn() as server:
        for path in ("/v1/other", "/v1/messages/count_tokens"):
            try:
                ask(server, FIRST, path=path)
            except urllib.error.HTTPError:
                pass
        assert server.other == [{"method": "POST", "path": "/v1/other"}, {"method": "POST", "path": "/v1/messages/count_tokens"}]
        assert server.requests == []


def test_it_answers_over_https(tmp_path):
    import shutil
    import ssl
    import subprocess

    import pytest
    if shutil.which("openssl") is None:
        pytest.skip("openssl is not installed")
    cert, key = str(tmp_path / "cert.pem"), str(tmp_path / "key.pem")
    subprocess.run(["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-days", "2", "-subj", "/CN=stand-in",
                    "-addext", "subjectAltName=IP:127.0.0.1", "-keyout", key, "-out", cert], check=True, capture_output=True)
    with standin.StandIn(command="ls -l", tls=(cert, key)) as server:
        assert server.scheme == "https"
        request = urllib.request.Request(f"https://127.0.0.1:{server.port}/v1/messages", method="POST",
                                         data=json.dumps({"model": "m", "messages": FIRST, "tools": TOOLS}).encode())
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}),
                                             urllib.request.HTTPSHandler(context=ssl.create_default_context(cafile=cert)))
        with opener.open(request, timeout=10) as reply:
            assert reply.status == 200 and "ls -l" in reply.read().decode()
