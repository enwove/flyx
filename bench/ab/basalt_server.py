# Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
"""Expose a single resident Basalt engine to the token-ID streaming benchmark.

    python bench/ab/basalt_server.py --port 8081 -- basalt --model PACK --max-context 262144

Basalt's HTTP routes stream decoded text. Its --serve protocol exposes token IDs and prompt reuse.
GEN cannot ignore EOS. A run that hits EOS fails the fixed-length benchmark.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from contextlib import contextmanager, suppress
from http.server import BaseHTTPRequestHandler, HTTPServer


def generate(engine, ids, count):
    engine.stdin.write(f"GEN {count} temperature=0 {','.join(map(str, ids))}\n")
    engine.stdin.flush()
    emitted = 0
    for line in engine.stdout:
        fields = line.split()
        if not fields:
            continue
        if fields[0] == "ERR":
            raise RuntimeError(line.strip())
        if fields[0] == "T":
            if len(fields) != 2 or not fields[1].isdecimal() or emitted >= count:
                raise RuntimeError("invalid or excess Basalt token")
            emitted += 1
            yield int(fields[1])
        elif fields[0] == "DONE":
            # The engine reports both the prompt length and the rows actually read.
            if len(fields) < 15 or int(fields[1]) != emitted or int(fields[2]) != len(ids):
                raise RuntimeError("Basalt reported inconsistent token counts")
            if fields[5] != "length" or emitted != count:
                raise RuntimeError(f"Basalt finished with {fields[5]} after {emitted}/{count} tokens "
                                   "(GEN cannot ignore EOS)")
            if int(fields[8]) or int(fields[14]) != len(ids):
                raise RuntimeError("Basalt reused or skipped prompt tokens")
            return
    raise RuntimeError("Basalt exited before DONE")


class Handler(BaseHTTPRequestHandler):
    disable_nagle_algorithm = True

    def event(self, data):
        self.wfile.write(b"data: " + json.dumps(data).encode() + b"\n\n")
        self.wfile.flush()

    def do_POST(self):
        if self.path != "/v1/completions":
            return self.send_error(404)
        try:
            size = int(self.headers.get("Content-Length", 0))
            if size <= 0:
                raise ValueError("expected a JSON body with Content-Length")
            body = json.loads(self.rfile.read(size))
            if not isinstance(body, dict):
                raise ValueError("expected a JSON object")
            ids, count = body.get("prompt"), body.get("max_tokens")
            if not isinstance(ids, list) or not ids or not all(type(t) is int and 0 <= t < 2**31 for t in ids):
                raise ValueError("expected nonnegative integer prompt IDs")
            if type(count) is not int or count < 1 or len(ids) + count > self.server.context:
                raise ValueError("invalid max_tokens or request exceeds the context")
            if (body.get("temperature") != 0 or body.get("stream") is not True
                    or body.get("return_token_ids") is not True or body.get("prefix_reuse") is not False):
                raise ValueError("expected greedy token-ID streaming without prefix reuse")
        except ValueError as exc:
            return self.send_error(400, str(exc))

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        engine = self.server.engine
        try:
            for token in generate(engine, ids, count):
                self.event({"choices": [{"index": 0, "token_ids": [token], "finish_reason": None}]})
            self.event({"choices": [{"index": 0, "token_ids": [], "finish_reason": "length"}],
                        "usage": {"prompt_tokens": len(ids), "completion_tokens": count,
                                  "prompt_tokens_details": {"cached_tokens": 0}}})
            self.wfile.write(b"data: [DONE]\n\n")
        except (OSError, RuntimeError, ValueError) as exc:
            # The protocol has no request IDs. Never let an incomplete reply leak into the next request.
            self.log_error("%s", exc)
            engine.kill()
            with suppress(OSError):
                self.event({"error": {"message": str(exc)}})


@contextmanager
def adapter(command, port):
    with subprocess.Popen([*command, "--serve", "--prompt-cache", "0"], stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE, text=True, encoding="utf-8") as engine:
        try:
            for line in engine.stdout:
                if line.startswith("ERR"):
                    raise RuntimeError(line.strip())
                if line.startswith("READY "):
                    context = int(line.split()[1])
                    break
            else:
                raise RuntimeError("Basalt exited before READY")
            # A single request owns both pipes through DONE.
            with HTTPServer(("127.0.0.1", port), Handler) as server:
                server.engine, server.context = engine, context
                yield server
        finally:
            if engine.poll() is None:
                engine.kill()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8081)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if len(args.command) < 2 or args.command[0] != "--":
        parser.error("expected -- basalt --model PACK [options]")
    if any(arg.split("=")[0] in ("--serve", "--prompt-cache") for arg in args.command):
        parser.error("the adapter sets --serve and --prompt-cache")
    with adapter(args.command[1:], args.port) as server:
        print(f"Basalt ready at http://127.0.0.1:{server.server_port}", flush=True)
        server.timeout = 1
        while server.engine.poll() is None:
            server.handle_request()
        sys.exit("Basalt engine stopped")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
