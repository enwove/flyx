# Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
"""Exercise flyx bench --url against fragmented HTTP streams without a model or GPU."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time

PROMPT = [37, 8, 57]
REPLY = [0, 11, 11, 73]


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    disable_nagle_algorithm = True

    def log_message(self, *args):
        pass

    def event(self, data):
        payload = data if isinstance(data, str) else json.dumps(data)
        line = f"data: {payload}\r\n\r\n".encode()
        # Split both the SSE prefix and its JSON across HTTP chunks.
        for part in (line[:3], line[3:12], line[12:]):
            self.wfile.write(b"%x\r\n" % len(part) + part + b"\r\n")

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.calls.append((self.path, body))
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()
        try:
            self.reply(self.server.api, self.server.case, len(self.server.calls))
            self.wfile.write(b"0\r\n\r\n")
        except (BrokenPipeError, ConnectionResetError):
            pass  # Invalid streams may be rejected before the final event.

    def reply(self, api, case, call):
        # A distinct warm-up checks which requests are included in the report.
        ids = [91, 92, 93, 94] if case == "ok" and call == 1 else REPLY
        if case in ("early", "short"):
            ids = ids[:2]
        if case == "invalid":
            ids = [0, 11, 11, 2**64 - 1]
        cached = int(case == "reused")
        if api == "llamacpp":
            for i, token in enumerate(ids):
                self.event({"tokens": [token], "stop": False, "tokens_predicted": i + 1})
                if not i:
                    time.sleep(0.02)
            # tokens_cached counts the slot's tokens, not the reused prefix.
            self.event({"tokens": [], "stop": True, "stop_type": "limit", "truncated": False,
                        "tokens_evaluated": len(PROMPT), "tokens_predicted": len(ids),
                        "tokens_cached": 6, "timings": {"cache_n": cached}})
            return  # /completion ends at EOF without [DONE].
        if api == "sglang":
            for start, end in ((0, 1), (1, 3), (3, 4)):
                reason = {"type": "length", "length": end} if end == len(ids) else None
                if case == "premature":
                    reason = {"type": "length", "length": 1} if end == 1 else None
                self.event({"output_ids": ids[start:end] if call % 2 else ids[:end],
                            "meta_info": {"completion_tokens": end, "prompt_tokens": len(PROMPT),
                                          "cached_tokens": cached, "finish_reason": reason}})
                if not start:
                    time.sleep(0.02)
        else:
            if case != "empty":
                self.event({"choices": [{"token_ids": ids[:1], "text": ""}]})
                time.sleep(0.02)
                self.event({"choices": [{"token_ids": ids[1:]}]})
            # Stream finalization counts toward output_tok_s, but not the first-to-last ID rate.
            time.sleep(0.08)
            finish = {"choices": [{"token_ids": [], "finish_reason": "stop" if case in ("early", "stop") else "length"}]}
            usage = {"prompt_tokens": len(PROMPT), "completion_tokens": len(ids),
                     "prompt_tokens_details": {"cached_tokens": cached}}
            if api == "flyx":
                self.event(finish)
                finish = {"choices": []}
            self.event({**finish, "usage": usage})
        if case != "missing_done":
            self.event("[DONE]")


def check_request(api, path, body):
    assert body["stream"] is True
    params = body.get("sampling_params", body)
    assert params["temperature"] == 0 and params["ignore_eos"] is True
    if api == "sglang":
        assert path == "/generate" and body["input_ids"] == PROMPT and params["max_new_tokens"] == 4
    elif api == "llamacpp":
        assert path == "/completion" and body["prompt"] == PROMPT and body["n_predict"] == 4
        assert body["return_tokens"] and not body["cache_prompt"]
        assert "prompt" not in body["response_fields"] and "timings" in body["response_fields"]
    else:
        assert path == "/v1/completions" and body["prompt"] == PROMPT and body["max_tokens"] == 4
        assert body["presence_penalty"] == body["frequency_penalty"] == 0
        assert body["return_token_ids"] and not body["prefix_reuse"] and body["stream_options"]["include_usage"]


def check(server, api, case):
    server.api, server.case, server.calls = api, case, []
    url = f"http://127.0.0.1:{server.server_port}"
    cmd = [exe, "bench", "--url", url, "--api", api, "--prompts", prompts, "-n", "4", "--json", output]
    if case == "ok":
        cmd.extend(["--repeat", "2", "--warmup", "1"])
    env = dict(os.environ, NO_PROXY="127.0.0.1", no_proxy="127.0.0.1")
    output.unlink(missing_ok=True)
    run = subprocess.run(cmd, capture_output=True, env=env, timeout=20)
    assert len(server.calls) == (3 if case == "ok" else 1), (api, case, run.stderr)
    for path, body in server.calls:
        check_request(api, path, body)
    if api == "sglang":
        salts = [body["cache_salt"] for _, body in server.calls]
        assert all(salts) and len(set(salts)) == len(salts)
    if case != "ok":
        assert run.returncode != 0, (api, case)
        return
    assert run.returncode == 0, (api, run.stderr)
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["client_version"] and report["command"][1:] == list(map(str, cmd[1:]))
    rows = report["requests"]
    assert len(rows) == 2
    for key, value in report["median"].items():
        assert math.isclose(value, (rows[0][key] + rows[1][key]) / 2)
    for row in rows:
        assert row["ids"] == REPLY and row["prompt_tokens"] == len(PROMPT), row
        assert row["prompt_sha256"] == hashlib.sha256(b"[37,8,57]").hexdigest()
        assert 0 < row["ttft_ms"] < row["last_token_ms"] <= row["e2e_ms"], row
        assert math.isclose(row["last_token_ms"], row["ttft_ms"] + row["decode_ms"], abs_tol=0.01), row
        assert math.isclose(row["tpot_ms"] * 3, row["e2e_ms"] - row["ttft_ms"], abs_tol=0.01), row
        assert math.isclose(row["output_tok_s"] * row["tpot_ms"], 1000, rel_tol=0.001), row
        assert math.isclose(row["decode_tok_s"] * row["decode_ms"], 3000, rel_tol=0.001), row
    assert max(r["decode_ms"] for r in rows) > 10, rows  # includes the pause after the first token
    if api in ("flyx", "basalt"):
        assert max(r["e2e_ms"] - r["last_token_ms"] for r in rows) > 40, rows
        assert any(r["output_tok_s"] < r["decode_tok_s"] for r in rows), rows


exe = Path(sys.argv[1]).resolve()
with tempfile.TemporaryDirectory() as tmp, ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
    prompts, output = Path(tmp) / "input.jsonl", Path(tmp) / "report.json"
    prompts.write_text(json.dumps({"ids": PROMPT}) + "\n", encoding="utf-8")
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05})
    thread.start()
    try:
        for api in ("flyx", "basalt", "llamacpp", "sglang"):
            check(server, api, "ok")
            check(server, api, "reused")
        check(server, "flyx", "empty")
        check(server, "flyx", "stop")
        check(server, "flyx", "invalid")
        check(server, "flyx", "missing_done")
        check(server, "flyx", "short")
        check(server, "sglang", "premature")
        check(server, "basalt", "early")
        calls = len(server.calls)
        cmd = [exe, "bench", "--url", f"http://127.0.0.1:{server.server_port}", "--prompts", prompts]
        for flags in (["-n", "1"], ["--repeat", "0"], ["--warmup", "-1"], ["--api", "unknown"],
                      ["--reuse-session"], ["--json", prompts]):
            assert subprocess.run(cmd + flags, capture_output=True, timeout=10).returncode != 0, flags
        assert json.loads(prompts.read_text()) == {"ids": PROMPT}
        for bad in ({"ids": []}, {"question": "hi"}, {"ids": PROMPT, "prefix_reuse": True}):
            prompts.write_text(json.dumps(bad) + "\n", encoding="utf-8")
            assert subprocess.run(cmd, capture_output=True, timeout=10).returncode != 0, bad
        assert len(server.calls) == calls
    finally:
        server.shutdown()
        thread.join()
