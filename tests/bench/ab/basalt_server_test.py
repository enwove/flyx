# Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
"""Exercise the loopback benchmark adapter against a fake Basalt --serve process."""
from __future__ import annotations

import http.client
import json
import sys
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "bench/ab"))
sys.path.insert(0, str(ROOT / "tests/common"))
import basalt_server  # noqa: E402
from check import check, finish  # noqa: E402


def fake_engine():
    if sys.argv[2:] != ["--model", "pack", "--serve", "--prompt-cache", "0"]:
        raise SystemExit(2)
    print("INFO example\nREADY 262144 stop", flush=True)
    for turn, line in enumerate(sys.stdin):
        verb, count, sampling, prompt = line.split()
        ids = list(map(int, prompt.split(",")))
        if verb != "GEN" or sampling != "temperature=0" or ids[0] == 7:
            print("ERR failed request", flush=True)
            continue
        n = 1 if ids[0] == 6 else int(count)
        for i in range(n):
            print(f"T {ids[-1] + turn + i}", flush=True)
        if ids[0] == 8:
            return
        reason = "stop" if ids[0] == 6 else "length"
        reused = int(ids[0] == 3)
        read = len(ids) - int(ids[0] == 4)
        reported = n + int(ids[0] == 5)
        prompt_count = len(ids) + int(ids[0] == 9)
        print(f"DONE {reported} {prompt_count} 42 1 {reason} 0 0 {reused} 0 0 0 0 0 {read} 0 1 42", flush=True)


def request(server, ids, count=3):
    body = {"prompt": ids, "temperature": 0, "stream": True, "return_token_ids": True,
            "prefix_reuse": False, "ignore_eos": True, "stream_options": {"include_usage": True}, "max_tokens": count}
    conn = http.client.HTTPConnection(*server.server_address, timeout=10)
    try:
        conn.request("POST", "/v1/completions", json.dumps(body), {"Content-Type": "application/json"})
        response = conn.getresponse()
        if response.status != 200:
            return response.status
        events = [line[6:].strip() for line in response if line.startswith(b"data: ")]
        return [json.loads(s) if s != b"[DONE]" else "[DONE]" for s in events]
    finally:
        conn.close()


def run():
    command = [sys.executable, "-I", "-B", __file__, "fake", "--model", "pack"]
    with basalt_server.adapter(command, 0) as server:
        thread = threading.Thread(target=server.serve_forever, args=(0.01,))
        thread.start()
        try:
            check(server.server_address[0] == "127.0.0.1", "listens on loopback only")
            check(request(server, [True]) == 400, "invalid token rejected before generation")
            check(request(server, [1], 262144) == 400, "does not truncate to fit")
            warm = request(server, [1, 0], 1)
            check(warm[0]["choices"][0]["token_ids"] == [0], "warm-up streams token zero")
            reply = request(server, [2, 5, 11])
            check([e["choices"][0]["token_ids"] for e in reply[:-2]] == [[12], [13], [14]],
                  "one resident engine, incremental token IDs")
            check(reply[-1] == "[DONE]" and reply[-2]["choices"][0]["finish_reason"] == "length"
                  and reply[-2]["usage"] == {"prompt_tokens": 3, "completion_tokens": 3,
                                            "prompt_tokens_details": {"cached_tokens": 0}}, "verified usage")
        finally:
            server.shutdown()
            thread.join()
    for token, error in ((3, "reused"), (4, "skipped"), (5, "counts"), (6, "EOS"), (7, "ERR"), (8, "before DONE"),
                         (9, "counts")):
        with basalt_server.adapter(command, 0) as server:
            thread = threading.Thread(target=server.handle_request)
            thread.start()
            reply = request(server, [token])
            thread.join()
            check(error in reply[-1]["error"]["message"] and "[DONE]" not in reply,
                  f"invalid run rejected ({error})", reply)
            check(server.engine.wait(timeout=5) is not None, "failed engine cannot serve another request")
    return finish("basalt_server")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "fake":
        fake_engine()
    else:
        sys.exit(run())
