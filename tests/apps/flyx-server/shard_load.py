# Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
"""HTTP-layer --shard / POST /v1/load "shards" tests:
  - CLI `flyx serve MODEL --shard SHARD` loads a PLE-less Qwen4 GGUF beside its PLE-only GGUF, reports "shards" in
    GET /v1/load, and produces the exact same greedy completion as the whole model file;
  - POST /v1/load with "shards": [ple_table] loads a partial split GGUF missing its PLE shard, matching whole output;
  - POST /v1/load with a missing shard or duplicate overriding PLE shards fails cleanly without taking the server down.

    shard_load.py FLYX QWEN4EXP_ASSET_DIR
"""
import json
import os
from pathlib import Path
import sys
import tempfile
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from local_server import serve, server_env

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "common"))
from check import check, finish  # noqa: E402


def call(origin, path, body=None):
    data = None if body is None else json.dumps(body).encode()
    req = Request(origin + path, data=data, headers={"Content-Type": "application/json"})
    try:
        with urlopen(req, timeout=30) as reply:
            return reply.status, json.load(reply)
    except HTTPError as e:
        return e.code, json.loads(e.read() or b"{}")


def settle(origin, seconds=60):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        _, s = call(origin, "/v1/load")
        if s.get("state") in ("ready", "failed", "idle", None) and "elapsed_s" not in s:
            return s
        time.sleep(0.1)
    raise RuntimeError("the load did not end")


def reply(origin):
    code, r = call(origin, "/v1/completions", {"prompt": "hello", "max_tokens": 8, "temperature": 0})
    if code != 200:
        raise RuntimeError(f"completions failed ({code}): {r}")
    return r["choices"][0]["text"]


def main():
    exe, assets = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
    whole = str(assets / "qwen4_moe.gguf")
    no_ple = str(assets / "qwen4_moe-no-ple.gguf")
    ple = str(assets / "ple-qwen4_moe.gguf")
    partial = str(assets / "qwen4_split_partial" / "qwen4_moe-00001-of-00003.gguf")

    tmp = Path(tempfile.mkdtemp(prefix="flyx-shard-load-"))
    try:
        env = server_env(tmp / "config", exe)
        # 1. Start the server directly with `flyx serve no-ple.gguf --shard ple.gguf`.
        def run(origin):
            st = settle(origin)
            code, st = call(origin, "/v1/load")
            check(code == 200 and st.get("state") == "ready" and st.get("loaded", {}).get("shards") == [ple],
                  "CLI --shard loads PLE-less model and reports shards in GET /v1/load", json.dumps(st)[:400])
            sharded_text = reply(origin)

            # 2. Load the whole model via POST /v1/load and confirm exact greedy parity.
            code, _ = call(origin, "/v1/load", {"model": whole, "speculative": False})
            st = settle(origin)
            check(code == 202 and st.get("state") == "ready" and not st.get("loaded", {}).get("shards"),
                  "POST /v1/load loads whole model with empty shards", json.dumps(st)[:400])
            whole_text = reply(origin)
            check(sharded_text == whole_text, "CLI --shard completion matches whole model",
                  f"sharded={sharded_text!r} whole={whole_text!r}")

            # 3. POST /v1/load with "shards" on a partial split GGUF missing its PLE shard.
            code, _ = call(origin, "/v1/load", {"model": partial, "shards": [ple], "speculative": False})
            st = settle(origin)
            check(code == 202 and st.get("state") == "ready" and st.get("loaded", {}).get("shards") == [ple],
                  "POST /v1/load with shards loads partial split GGUF", json.dumps(st)[:400])
            partial_text = reply(origin)
            check(partial_text == whole_text, "POST /v1/load partial split + shard matches whole model",
                  f"partial={partial_text!r} whole={whole_text!r}")

            # 4. Bad "shards" type is rejected cleanly (400).
            code, _ = call(origin, "/v1/load", {"model": no_ple, "shards": 123})
            check(code == 400, '"shards": 123 is refused (400)', str(code))

            # 5. Missing PLE shard fails cleanly naming --shard and keeps the server alive.
            code, _ = call(origin, "/v1/load", {"model": no_ple, "speculative": False})
            st = settle(origin)
            check(code == 202 and st.get("state") == "failed" and "--shard" in st.get("error", ""),
                  "POST /v1/load without required PLE shard fails naming --shard", json.dumps(st)[:400])

            # 6. Duplicate extra PLE shards overwriting a built-in PLE table fail cleanly.
            code, _ = call(origin, "/v1/load", {"model": whole, "shards": [ple, ple], "speculative": False})
            st = settle(origin)
            check(code == 202 and st.get("state") == "failed" and "is in" in st.get("error", ""),
                  "POST /v1/load rejects duplicate extra PLE shards", json.dumps(st)[:400])

            # Server remains responsive after failed loads.
            code, _ = call(origin, "/v1/load", {"model": whole, "speculative": False})
            st = settle(origin)
            check(code == 202 and st.get("state") == "ready" and reply(origin) == whole_text,
                  "server recovers cleanly after failed shard loads", json.dumps(st)[:400])

        serve(exe, tmp, env, model=[no_ple], on_ready=run, options=["--shard", ple, "--no-spec"], expect_name=None)
    finally:
        import shutil
        shutil.rmtree(tmp, ignore_errors=True)
    return finish("shard_load")


if __name__ == "__main__":
    raise SystemExit(main())
