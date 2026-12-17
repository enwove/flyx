# Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
"""Record a live Claude Code session's Messages requests while passing them through to a flyx server.

    python -I bench/replay/record_proxy.py --upstream http://127.0.0.1:8080 --listen 127.0.0.1:18090 \\
        --out trace.jsonl

Point Claude Code at the proxy (ANTHROPIC_BASE_URL=http://127.0.0.1:18090; bench/replay/fetch_prompts.py `record`
does it for a sandbox session) and use it as usual: every request goes to the upstream server and every response
comes back as the server sends it, a stream event by event, so tool use goes on turn after turn.  Each POST to
/v1/messages or /v1/messages/count_tokens is written to the trace, one JSON line a request, in the order the requests
arrived (`turn`), once its response has ended:

    {"turn": 0, "t": UNIX_S, "offset_s": S, "method": "POST", "path": "/v1/messages", "kind": "main",
     "headers": {...}, "body": {...}, "response": {"status": 200, "stream": true, "elapsed_ms": MS, "ttft_ms": MS,
     "message_id": "msg_...", "stop_reason": "...", "usage": {...}, "bytes": N}}

`kind` says what the request was for: Claude Code's x-claude-code-request-class (main, subagent, workflow, compaction,
auxiliary; sent with CLAUDE_CODE_GATEWAY_HINT_HEADERS=1, as `flyx serve`'s agent launcher sets), else "count_tokens"
for a count, else "main" for a request offering tools and "auxiliary" for one offering none (a title, a topic check).
bench/replay/trace_replay.py --only-main-turns replays the main turns alone.  The headers kept are the session and
request-class ones a replay sends again (KEPT_HEADERS): never Authorization, x-api-key or cookies.  Python stdlib only.
"""
from __future__ import annotations

import argparse
import http.client
import http.server
import json
import socketserver
import sys
import threading
import time
import urllib.parse

# What a replay sends again: the session a request names (placement, replacement) and its class (the request log's
# client_hints).  Credentials are never recorded.
KEPT_HEADERS = ("anthropic-version", "anthropic-beta", "x-claude-code-session-id", "x-claude-code-agent-id",
                "x-claude-code-request-class", "x-claude-code-compaction", "x-claude-code-context-compacted",
                "x-flyx-session-id", "x-session-id")
REQUEST_CLASSES = ("main", "subagent", "workflow", "compaction", "auxiliary")
# Hop-by-hop headers (RFC 9110 7.6.1) and the ones this proxy sets itself.
HOP_BY_HOP = {"connection", "keep-alive", "proxy-authenticate", "proxy-authorization", "proxy-connection", "te",
              "trailer", "transfer-encoding", "upgrade", "host", "content-length", "expect"}
RECORDED_PATHS = ("/v1/messages", "/v1/messages/count_tokens")
MAX_RECORDED_RESPONSE = 16 << 20  # a non-streamed response body parsed for its metadata, at most


def request_kind(path: str, headers, body) -> str:
    """What a recorded request was for (the module's docstring)."""
    hinted = (headers.get("x-claude-code-request-class") or "").strip()
    if hinted in REQUEST_CLASSES:
        return hinted
    if path.endswith("/count_tokens"):
        return "count_tokens"
    if isinstance(body, dict) and body.get("tools"):
        return "main"
    return "auxiliary"


class SseWatcher:
    """Reads the Messages stream as it passes for the trace's response metadata: the message id, its usage, why it
    stopped, and the time to its first content (a thinking, text or tool block)."""

    def __init__(self, started: float):
        self.started = started
        self.buffer = b""
        self.meta: dict = {}

    def feed(self, chunk: bytes):
        self.buffer += chunk
        while b"\n" in self.buffer:
            line, self.buffer = self.buffer.split(b"\n", 1)
            line = line.rstrip(b"\r")
            if not line.startswith(b"data:"):
                continue
            try:
                event = json.loads(line[5:])
            except ValueError:
                continue
            self.see(event)

    def see(self, event: dict):
        kind = event.get("type")
        if kind == "message_start":
            message = event.get("message") or {}
            self.meta["message_id"] = message.get("id")
            self.meta["usage"] = dict(message.get("usage") or {})
        elif kind in ("content_block_start", "content_block_delta") and "ttft_ms" not in self.meta:
            delta = event.get("delta") or {}
            block = event.get("content_block") or {}
            if (kind == "content_block_delta" and delta.get("type") != "signature_delta") or \
                    block.get("type") == "tool_use":
                self.meta["ttft_ms"] = round((time.perf_counter() - self.started) * 1000, 3)
        elif kind == "message_delta":
            self.meta["stop_reason"] = (event.get("delta") or {}).get("stop_reason")
            self.meta.setdefault("usage", {}).update(event.get("usage") or {})
        elif kind == "error":
            self.meta["error"] = event.get("error")


class TraceWriter:
    """The trace file: turn numbers handed out as requests arrive, lines written as their responses end."""

    def __init__(self, path):
        self.lock = threading.Lock()
        self.file = open(path, "a", encoding="utf-8", newline="\n") if path else None
        self.next_turn = 0
        self.started = time.time()
        self.records: list[dict] = []  # what was written, for an in-process caller (fetch_prompts.py, tests)

    def take_turn(self) -> int:
        with self.lock:
            turn = self.next_turn
            self.next_turn += 1
            return turn

    def write(self, record: dict):
        with self.lock:
            self.records.append(record)
            if self.file:
                self.file.write(json.dumps(record, ensure_ascii=False) + "\n")
                self.file.flush()

    def wait_for(self, count: int, timeout_s: float = 10.0) -> bool:
        """Wait until `count` records are written: a response's line follows its last byte to the client."""
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            with self.lock:
                if len(self.records) >= count:
                    return True
            time.sleep(0.01)
        return False

    def close(self):
        with self.lock:
            if self.file:
                self.file.close()
                self.file = None


class ProxyHandler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server: "RecordingProxy"

    def log_message(self, fmt, *args):  # quiet: Claude Code makes many requests
        if self.server.verbose:
            sys.stderr.write("record_proxy: " + (fmt % args) + "\n")

    def do_GET(self):
        self.forward()

    def do_POST(self):
        self.forward()

    def do_PUT(self):
        self.forward()

    def do_DELETE(self):
        self.forward()

    def do_PATCH(self):
        self.forward()

    def do_HEAD(self):
        self.forward()

    def do_OPTIONS(self):
        self.forward()

    def read_body(self) -> bytes:
        if "chunked" in (self.headers.get("Transfer-Encoding") or "").lower():
            body = bytearray()
            while True:
                size = int(self.rfile.readline().split(b";", 1)[0].strip() or b"0", 16)
                if size == 0:
                    while self.rfile.readline() not in (b"\r\n", b"\n", b""):
                        pass  # trailers
                    return bytes(body)
                body += self.rfile.read(size)
                self.rfile.readline()  # the chunk's CRLF
        length = int(self.headers.get("Content-Length") or 0)
        return self.rfile.read(length) if length > 0 else b""

    def forward(self):
        raw = self.read_body()
        path_only = urllib.parse.urlsplit(self.path).path
        recorded = self.command == "POST" and path_only in RECORDED_PATHS
        body = None
        record = None
        if recorded:
            try:
                body = json.loads(raw)
            except ValueError:
                body = None
            headers = {k.lower(): v for k, v in self.headers.items()}
            record = {"turn": self.server.trace.take_turn(), "t": round(time.time(), 6),
                      "offset_s": round(time.time() - self.server.trace.started, 6), "method": self.command,
                      "path": path_only, "kind": request_kind(path_only, headers, body),
                      "headers": {k: headers[k] for k in KEPT_HEADERS if k in headers},
                      "body": body if body is not None else raw.decode("utf-8", "replace")}
        started = time.perf_counter()
        upstream = self.server.connect()
        out_headers = {k: v for k, v in self.headers.items() if k.lower() not in HOP_BY_HOP}
        if recorded:  # the response is read on its way for the trace: as plain text
            out_headers = {k: v for k, v in out_headers.items() if k.lower() != "accept-encoding"}
            out_headers["Accept-Encoding"] = "identity"
        out_headers["Host"] = self.server.upstream_host
        if raw or self.command in ("POST", "PUT", "PATCH"):
            out_headers["Content-Length"] = str(len(raw))
        try:
            upstream.request(self.command, self.server.upstream_prefix + self.path, body=raw or None,
                             headers=out_headers)
            response = upstream.getresponse()
        except OSError as exc:
            upstream.close()
            message = json.dumps({"type": "error", "error": {"type": "api_error",
                                                             "message": f"record_proxy: upstream unreachable: {exc}"}})
            self.send_response(502)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(message)))
            self.end_headers()
            self.wfile.write(message.encode())
            if record:
                record["response"] = {"status": 502, "error": str(exc)}
                self.server.trace.write(record)
            return
        streamed = "text/event-stream" in (response.getheader("Content-Type") or "")
        watcher = SseWatcher(started) if recorded and streamed else None
        kept = bytearray()
        sent = 0
        try:
            self.send_response_only(response.status, response.reason)
            for name, value in response.getheaders():
                if name.lower() not in HOP_BY_HOP:
                    self.send_header(name, value)
            known_length = response.getheader("Content-Length")
            chunked = known_length is None and self.command != "HEAD" and response.status not in (204, 304)
            if known_length is not None:
                self.send_header("Content-Length", known_length)
            elif chunked:
                self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            while self.command != "HEAD":
                # read1: what has arrived, without waiting for a full buffer, so each SSE event goes on at once.
                chunk = response.read1(65536)
                if not chunk:
                    break
                sent += len(chunk)
                if watcher:
                    watcher.feed(chunk)
                elif recorded and len(kept) < MAX_RECORDED_RESPONSE:
                    kept += chunk
                if chunked:
                    self.wfile.write(b"%x\r\n%s\r\n" % (len(chunk), chunk))
                else:
                    self.wfile.write(chunk)
                self.wfile.flush()
            if chunked:
                self.wfile.write(b"0\r\n\r\n")
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            self.close_connection = True  # the client went away; closing upstream cancels the request there
        finally:
            upstream.close()
            if record is not None:
                meta = {"status": response.status, "stream": streamed,
                        "elapsed_ms": round((time.perf_counter() - started) * 1000, 3), "bytes": sent}
                if watcher:
                    meta.update(watcher.meta)
                else:
                    try:
                        answer = json.loads(bytes(kept))
                    except ValueError:
                        answer = None
                    if isinstance(answer, dict):
                        for key, field in (("message_id", "id"), ("stop_reason", "stop_reason"),
                                           ("usage", "usage"), ("input_tokens", "input_tokens"),
                                           ("error", "error")):
                            if field in answer:
                                meta[key] = answer[field]
                record["response"] = meta
                self.server.trace.write(record)


class RecordingProxy(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, listen, upstream: str, trace: TraceWriter, verbose=False):
        parts = urllib.parse.urlsplit(upstream)
        if parts.scheme not in ("http", "https") or not parts.hostname:
            raise ValueError(f"--upstream must be an http:// or https:// URL, not {upstream!r}")
        self.upstream_scheme = parts.scheme
        self.upstream_hostname = parts.hostname
        self.upstream_port = parts.port or (443 if parts.scheme == "https" else 80)
        self.upstream_host = parts.netloc
        self.upstream_prefix = parts.path.rstrip("/")
        self.trace = trace
        self.verbose = verbose
        super().__init__(listen, ProxyHandler)

    def connect(self):
        cls = http.client.HTTPSConnection if self.upstream_scheme == "https" else http.client.HTTPConnection
        # Long prompts can take minutes to prefill before the first byte: no read timeout of the proxy's own.
        return cls(self.upstream_hostname, self.upstream_port, timeout=None)

    @property
    def url(self) -> str:
        host, port = self.server_address[:2]
        return f"http://{host}:{port}"


def start(upstream: str, out, listen=("127.0.0.1", 0), verbose=False):
    """A proxy serving on a thread of its own: (proxy, thread).  proxy.url is where to point the client;
    proxy.shutdown() then proxy.trace.close() end it."""
    proxy = RecordingProxy(listen, upstream, TraceWriter(out), verbose)
    thread = threading.Thread(target=proxy.serve_forever, name="record_proxy", daemon=True)
    thread.start()
    return proxy, thread


def parse_listen(text: str):
    host, _, port = text.rpartition(":")
    return (host or "127.0.0.1", int(port))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--upstream", required=True, help="the flyx server, e.g. http://127.0.0.1:8080")
    ap.add_argument("--listen", default="127.0.0.1:18090", help="HOST:PORT to serve on (port 0: any free one)")
    ap.add_argument("--out", required=True, help="the trace (JSONL), appended to")
    ap.add_argument("--verbose", action="store_true", help="log every request to stderr")
    a = ap.parse_args(argv)
    proxy = RecordingProxy(parse_listen(a.listen), a.upstream, TraceWriter(a.out), a.verbose)
    print(f"record_proxy: {proxy.url} -> {a.upstream}, recording to {a.out} (Ctrl+C ends)", flush=True)
    try:
        proxy.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        proxy.server_close()
        proxy.trace.close()
        print(f"record_proxy: {proxy.trace.next_turn} requests recorded", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
