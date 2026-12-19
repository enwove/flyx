# Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
"""bench/replay/record_proxy.py in front of a stand-in Messages server (no model): a stream passes through event by
event (its first content reaches the client while the server still holds the rest) and byte for byte, a whole reply
and other paths pass as they are, and the trace holds each Messages request in arrival order with its kind, the kept
headers (never a credential) and its response's metadata."""
from pathlib import Path
import http.client
import json
import sys
import tempfile
import threading

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[2] / "bench" / "replay"))
import mock_messages_server  # noqa: E402
import record_proxy  # noqa: E402


def post(url, path, body, headers=None):
    host, port = url[len("http://"):].split(":")
    conn = http.client.HTTPConnection(host, int(port), timeout=30)
    conn.request("POST", path, json.dumps(body), {"Content-Type": "application/json", **(headers or {})})
    return conn, conn.getresponse()


def main():
    upstream = mock_messages_server.start(delay_ms=5)
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "trace.jsonl"
        proxy, _ = record_proxy.start(upstream.url, out)
        try:
            # 1. A streamed main turn: the first thinking delta arrives while the server waits on the gate, so the
            # proxy did not hold the stream back; the client's bytes are the server's.
            upstream.gate = threading.Event()
            body = {"model": "m", "max_tokens": 6, "stream": True, "messages": [{"role": "user", "content": "hi"}],
                    "tools": [{"name": "lookup", "input_schema": {"type": "object"}}]}
            headers = {"Authorization": "Bearer secret", "x-api-key": "secret", "Cookie": "a=b",
                       "x-claude-code-session-id": "s1", "x-claude-code-request-class": "main",
                       "anthropic-version": "2023-06-01"}
            conn, response = post(proxy.url, "/v1/messages", body, headers)
            assert response.status == 200 and response.getheader("Content-Type") == "text/event-stream"
            received = b""
            while b"thinking_delta" not in received:
                line = response.readline()
                assert line, "the stream ended before its first content"
                received += line
            assert not upstream.gate.is_set()
            upstream.gate.set()
            received += response.read()
            conn.close()
            upstream.gate = None
            events = [json.loads(l[5:]) for l in received.split(b"\n") if l.startswith(b"data:")]
            assert events[0]["type"] == "message_start" and events[-1]["type"] == "message_stop", events
            assert any(e.get("delta", {}).get("type") == "input_json_delta" for e in events)
            seen = upstream.seen[-1]
            assert seen["body"] == body and seen["headers"]["authorization"] == "Bearer secret", seen

            # 2. A whole reply, a side request with no class header (no tools: auxiliary), a count and a GET.
            conn, response = post(proxy.url, "/v1/messages", {"model": "m", "max_tokens": 3,
                                                              "messages": [{"role": "user", "content": "title?"}]})
            whole = json.loads(response.read())
            conn.close()
            assert whole["type"] == "message" and whole["content"][1]["text"], whole
            conn, response = post(proxy.url, "/v1/messages/count_tokens",
                                  {"model": "m", "messages": [{"role": "user", "content": "x"}]})
            assert json.loads(response.read())["input_tokens"] > 0
            conn.close()
            host, port = proxy.url[len("http://"):].split(":")
            conn = http.client.HTTPConnection(host, int(port), timeout=30)
            conn.request("GET", "/v1/models")
            assert json.loads(conn.getresponse().read())["data"][0]["id"] == "mock model"
            conn.close()
            assert proxy.trace.wait_for(3), proxy.trace.records
        finally:
            proxy.shutdown()
            proxy.server_close()
            proxy.trace.close()
        # A line is written as its response ends, which need not be the order the requests arrived in: by turn.
        rows = sorted((json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()),
                      key=lambda r: r["turn"])
        assert [r["turn"] for r in rows] == [0, 1, 2], rows
        assert [r["kind"] for r in rows] == ["main", "auxiliary", "count_tokens"], rows
        first = rows[0]
        assert first["body"] == body and first["path"] == "/v1/messages", first
        assert first["headers"] == {"x-claude-code-session-id": "s1", "x-claude-code-request-class": "main",
                                    "anthropic-version": "2023-06-01"}, first["headers"]
        assert "secret" not in out.read_text(encoding="utf-8")
        meta = first["response"]
        assert meta["status"] == 200 and meta["stream"] and meta["message_id"].startswith("msg_"), meta
        assert meta["stop_reason"] == "end_turn" and meta["usage"]["output_tokens"] == 4, meta
        assert meta["ttft_ms"] >= 5 and meta["elapsed_ms"] >= meta["ttft_ms"], meta
        assert rows[1]["response"]["message_id"] == whole["id"] and not rows[1]["response"]["stream"], rows[1]
        assert rows[2]["response"]["input_tokens"] > 0, rows[2]

    # The kind of a request: Claude Code's header first, else count / tools / none.
    kind = record_proxy.request_kind
    assert kind("/v1/messages", {"x-claude-code-request-class": "compaction"}, {"tools": [1]}) == "compaction"
    assert kind("/v1/messages", {"x-claude-code-request-class": "made-up"}, {"tools": [1]}) == "main"
    assert kind("/v1/messages/count_tokens", {}, {}) == "count_tokens"
    assert kind("/v1/messages", {}, {"tools": []}) == "auxiliary"
    upstream.shutdown()
    print("record_proxy_test: PASSED")


if __name__ == "__main__":
    main()
