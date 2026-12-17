# Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
"""A stand-in for `flyx serve`'s Messages API, for the replay tools' tests (no model): /v1/messages (streamed in
chunks as flyx streams it, or whole), /v1/messages/count_tokens, /v1/models and the request log /v1/requests.

A reply is a function of the request's messages and --salt alone: `max_tokens` tokens with "ignore_eos": true, at most
4 without (the model "ends"), a thinking block first, and a tool call after the text where the request offers tools.
The stream waits --delay-ms before its first content (its "prefill") and 1 ms a token after.  `gate`: a test's
threading.Event the stream waits on after its first content delta, to show a proxy passes events on as they come.

    python mock_messages_server.py --port N [--delay-ms MS] [--salt S]   # as a server process (trace_replay --abba)
"""
from __future__ import annotations

import argparse
import hashlib
import http.server
import json
import socketserver
import threading
import time
import urllib.parse


def reply_tokens(body: dict, salt: str) -> list[str]:
    seed = hashlib.sha256((salt + json.dumps(body.get("messages"), sort_keys=True)).encode()).hexdigest()
    limit = int(body.get("max_tokens") or 16)
    n = limit if body.get("ignore_eos") else min(limit, 4)
    return [f" {seed[(2 * i) % 60:(2 * i) % 60 + 4]}" for i in range(n)]


class Handler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server: "MockServer"

    def log_message(self, fmt, *args):
        pass

    def send_json(self, status, payload):
        data = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        path = urllib.parse.urlsplit(self.path).path
        if path == "/v1/models":
            return self.send_json(200, {"data": [{"id": "mock model", "max_model_len": 4096}]})
        if path == "/v1/requests":
            with self.server.lock:
                return self.send_json(200, {"enabled": True, "requests": list(reversed(self.server.log[-50:]))})
        if path == "/health":
            return self.send_json(200, {"status": "ok"})
        self.send_json(404, {"error": "not found"})

    def do_POST(self):
        raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
        body = json.loads(raw)
        path = urllib.parse.urlsplit(self.path).path
        with self.server.lock:
            self.server.seen.append({"path": path, "body": body,
                                     "headers": {k.lower(): v for k, v in self.headers.items()}})
            self.server.counter += 1
            number = self.server.counter
        if path == "/v1/messages/count_tokens":
            return self.send_json(200, {"input_tokens": len(raw) // 4})
        if path != "/v1/messages":
            return self.send_json(404, {"error": "not found"})
        tokens = reply_tokens(body, self.server.salt)
        message_id = f"msg_{number:04d}"
        usage = {"input_tokens": 100 + number, "cache_creation_input_tokens": 0, "cache_read_input_tokens": number}
        stop = "max_tokens" if len(tokens) == int(body.get("max_tokens") or 16) else "end_turn"
        tool = {"name": "lookup", "input": {"q": tokens[0].strip()}} if body.get("tools") else None
        started = time.perf_counter()
        if not body.get("stream"):
            time.sleep(self.server.delay_s)
            content = [{"type": "thinking", "thinking": "hm", "signature": ""},
                       {"type": "text", "text": "".join(tokens)}]
            if tool:
                content.append({"type": "tool_use", "id": f"toolu_{number}", **tool})
            self.log(message_id, len(tokens), started)
            return self.send_json(200, {"id": message_id, "type": "message", "role": "assistant", "content": content,
                                        "stop_reason": stop, "usage": dict(usage, output_tokens=len(tokens))})
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()

        def event(name, data):
            frame = f"event: {name}\ndata: {json.dumps(data)}\n\n".encode()
            self.wfile.write(b"%x\r\n%s\r\n" % (len(frame), frame))
            self.wfile.flush()

        event("message_start", {"type": "message_start", "message": {"id": message_id, "type": "message",
                                                                     "role": "assistant", "content": [],
                                                                     "usage": usage}})
        event("ping", {"type": "ping"})
        time.sleep(self.server.delay_s)  # the prompt's prefill
        event("content_block_start", {"type": "content_block_start", "index": 0,
                                      "content_block": {"type": "thinking", "thinking": "", "signature": ""}})
        event("content_block_delta", {"type": "content_block_delta", "index": 0,
                                      "delta": {"type": "thinking_delta", "thinking": "hm"}})
        if self.server.gate is not None:
            self.server.gate.wait(10)
        event("content_block_delta", {"type": "content_block_delta", "index": 0,
                                      "delta": {"type": "signature_delta", "signature": ""}})
        event("content_block_stop", {"type": "content_block_stop", "index": 0})
        event("content_block_start", {"type": "content_block_start", "index": 1,
                                      "content_block": {"type": "text", "text": ""}})
        for t in tokens:
            time.sleep(0.001)
            event("content_block_delta", {"type": "content_block_delta", "index": 1,
                                          "delta": {"type": "text_delta", "text": t}})
        event("content_block_stop", {"type": "content_block_stop", "index": 1})
        if tool:
            event("content_block_start", {"type": "content_block_start", "index": 2,
                                          "content_block": {"type": "tool_use", "id": f"toolu_{number}",
                                                            "name": tool["name"], "input": {}}})
            arguments = json.dumps(tool["input"])
            for piece in (arguments[:4], arguments[4:]):
                event("content_block_delta", {"type": "content_block_delta", "index": 2,
                                              "delta": {"type": "input_json_delta", "partial_json": piece}})
            event("content_block_stop", {"type": "content_block_stop", "index": 2})
        event("message_delta", {"type": "message_delta", "delta": {"stop_reason": stop, "stop_sequence": None},
                                "usage": dict(usage, output_tokens=len(tokens))})
        event("message_stop", {"type": "message_stop"})
        self.wfile.write(b"0\r\n\r\n")
        self.wfile.flush()
        self.log(message_id, len(tokens), started)

    def log(self, message_id, n, started):
        decode_ms = n * 1.0
        prefill_ms = max((time.perf_counter() - started) * 1000 - decode_ms, 0.0)
        with self.server.lock:
            self.server.log.append({"id": message_id, "timing": {"queue_ms": 0.0, "prefill_ms": round(prefill_ms, 3),
                                                                 "decode_ms": decode_ms}})


class MockServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True

    def __init__(self, port=0, delay_ms=10.0, salt=""):
        super().__init__(("127.0.0.1", port), Handler)
        self.delay_s = delay_ms / 1000
        self.salt = salt
        self.lock = threading.Lock()
        self.seen: list[dict] = []
        self.log: list[dict] = []
        self.counter = 0
        self.gate: threading.Event | None = None

    @property
    def url(self):
        return f"http://127.0.0.1:{self.server_address[1]}"


def start(**kwargs) -> MockServer:
    server = MockServer(**kwargs)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--delay-ms", type=float, default=10.0)
    ap.add_argument("--salt", default="")
    a = ap.parse_args()
    MockServer(a.port, a.delay_ms, a.salt).serve_forever()
