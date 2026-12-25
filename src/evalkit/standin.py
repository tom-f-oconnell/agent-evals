"""A stand-in for the model API, to try a harness from end to end without a model.

It answers the requests of the real ``claude`` program with a script: first it asks for one Bash
command, then it says that it is done. It can also answer the way the API does when a Claude
plan's usage limit is reached. Point the program at it with ``ANTHROPIC_BASE_URL`` and any made-up
token. No request leaves this machine and nothing is used up.

    server = StandIn(host="0.0.0.0", command="ls", limit_first=("claude-opus-5-6", "five_hour", 90))
    with server:
        ...  server.port, server.requests

It keeps no key or token: of the sign-in it notes only which header was there.
"""
from __future__ import annotations

import gzip
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

#: The token counts of every made-up reply.
USAGE = {"input_tokens": 10, "cache_creation_input_tokens": 1000, "cache_read_input_tokens": 2000, "output_tokens": 1}


class StandIn:
    """Listens until the ``with`` block ends.

    ``command`` is the Bash command it asks for. ``limit_first`` is ``(model, kind, seconds)``: the
    first session of that model is cut short by a usage limit of that kind, which lifts after so
    many seconds.
    """

    def __init__(self, *, host: str = "127.0.0.1", port: int = 0, command: str = "true",
                 limit_first: "tuple | None" = None):
        self.command, self.limit_first = command, limit_first
        self.requests: list = []
        self._limited = False
        self._lock = threading.Lock()
        stand_in = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args) -> None:
                pass

            def _send(self, code: int, body: bytes, kind: str = "application/json", headers: dict = {}) -> None:
                self.send_response(code)
                for name, value in {"content-type": kind, "content-length": str(len(body)), **headers}.items():
                    self.send_header(name, value)
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self) -> None:
                self._send(404, b'{"type":"error","error":{"type":"not_found_error","message":"a stand-in"}}')

            do_HEAD = do_GET

            def do_POST(self) -> None:
                raw = self.rfile.read(int(self.headers.get("content-length") or 0))
                if self.headers.get("content-encoding") == "gzip":
                    raw = gzip.decompress(raw)
                try:
                    body = json.loads(raw or b"{}")
                except ValueError:
                    body = {}
                if "/v1/messages" not in self.path or "count_tokens" in self.path:
                    return self.do_GET()
                self._send(*stand_in._answer(body, [h for h in ("authorization", "x-api-key") if self.headers.get(h)]))

        self._server = ThreadingHTTPServer((host, port), Handler)
        self.port = self._server.server_address[1]
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    def __enter__(self) -> "StandIn":
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._server.shutdown()
        self._server.server_close()

    def _answer(self, body: dict, signed_with: list) -> tuple:
        model, messages = body.get("model") or "", body.get("messages") or []
        tools = [t.get("name") for t in body.get("tools") or [] if isinstance(t, dict)]
        used = any(m.get("role") == "assistant" for m in messages)
        with self._lock:
            self.requests.append({"model": model, "tools": tools, "signed_with": signed_with, "messages": len(messages)})
            cut = bool(self.limit_first) and self.limit_first[0] == model and used and not self._limited
            self._limited = self._limited or cut
        now = int(time.time())
        if cut:
            _model, kind, seconds = self.limit_first
            return 429, json.dumps({"type": "error", "error": {"type": "rate_limit_error", "message": "A made-up limit."}}).encode(), \
                "application/json", {
                    "anthropic-ratelimit-unified-status": "rejected", "anthropic-ratelimit-unified-reset": str(now + int(seconds)),
                    "anthropic-ratelimit-unified-representative-claim": kind, "retry-after": str(int(seconds)),
                    "anthropic-ratelimit-unified-overage-status": "rejected", "x-should-retry": "false"}
        if not used and "Bash" in tools:
            block = {"type": "tool_use", "id": f"toolu_{len(self.requests)}", "name": "Bash", "input": {}}
            delta = {"type": "input_json_delta", "partial_json": json.dumps({"command": self.command, "description": "a scripted step"})}
            stop = "tool_use"
        else:
            block, delta, stop = {"type": "text", "text": ""}, {"type": "text_delta", "text": "Done, said the stand-in."}, "end_turn"
        events = [
            {"type": "message_start", "message": {"id": f"msg_standin_{len(self.requests)}", "type": "message", "role": "assistant",
                                                  "model": model, "content": [], "stop_reason": None, "stop_sequence": None,
                                                  "usage": USAGE}},
            {"type": "content_block_start", "index": 0, "content_block": block},
            {"type": "content_block_delta", "index": 0, "delta": delta},
            {"type": "content_block_stop", "index": 0},
            {"type": "message_delta", "delta": {"stop_reason": stop, "stop_sequence": None}, "usage": {"output_tokens": 20}},
            {"type": "message_stop"}]
        data = b"".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n".encode() for e in events)
        return 200, data, "text/event-stream", {
            "anthropic-ratelimit-unified-status": "allowed", "anthropic-ratelimit-unified-representative-claim": "five_hour",
            "anthropic-ratelimit-unified-reset": str(now + 7200),
            "anthropic-ratelimit-unified-5h-utilization": "0.01", "anthropic-ratelimit-unified-5h-reset": str(now + 7200),
            "anthropic-ratelimit-unified-7d-utilization": "0.01", "anthropic-ratelimit-unified-7d-reset": str(now + 90000)}
