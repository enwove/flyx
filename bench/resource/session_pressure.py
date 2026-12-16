# Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
"""Replay a prefix extension followed by two unrelated long prompts with the old KV slot still live."""
import argparse
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import secrets
import socket
import subprocess
import tempfile
import time
import urllib.request


def prompts(exe, model, corpus):
    # Re-tokenize after clipping characters. Token boundaries depend on the prefix and the model.
    with tempfile.TemporaryDirectory() as tmp:
        source = Path(tmp) / "prompt.txt"

        def count(text):
            source.write_text(text, encoding="utf-8")
            return len(subprocess.check_output([exe, "tokenize", model, "-f", source]).split())

        total = count(corpus)
        if not total:
            raise ValueError("empty prompt corpus")
        for target, start in [(4828, 800), (51776, 1400), (65536, 1400), (65536, 7000), (65536, 18000)]:
            length = max(1, round(target * len(corpus) / total))
            for _ in range(8):
                text = (corpus * (1 + (start + length) // len(corpus)))[start:start + length]
                n = count(text)
                if abs(n - target) < 6:
                    break
                length = max(1, round(length * target / max(1, n)))
            yield text


def replay(server, url, key, samples, out):
    http = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def request(route, data=None):
        headers = {"x-api-key": key, "anthropic-version": "2023-06-01",
                   "x-claude-code-session-id": "pressure", "Content-Type": "application/json"}
        body = json.dumps(data).encode() if data is not None else None
        req = urllib.request.Request(url + route, body, headers)
        with http.open(req, timeout=300) as response:
            return json.load(response)

    def telemetry():
        return request("/v1/telemetry?recent=1")

    deadline = time.monotonic() + 300
    while time.monotonic() < deadline:
        if server.poll() is not None:
            raise RuntimeError(f"server exited with code {server.returncode}")
        try:
            if request("/health").get("loaded"):
                break
        except OSError:
            pass
        time.sleep(.25)
    else:
        raise TimeoutError("model did not load")
    if telemetry()["server"]["pid"] != server.pid:
        raise RuntimeError("another server owns the port")

    with concurrent.futures.ThreadPoolExecutor(1) as worker:
        for i, text in enumerate(samples):
            payload = dict(model="local", messages=[dict(role="user", content=text)], max_tokens=8, temperature=0)
            begin = time.monotonic()
            reply = worker.submit(request, "/v1/messages", payload)
            first, free = None, None
            while not reply.done():
                sample = telemetry()
                state, dev = sample["state"], sample["device"]
                if state["phase"] == "prefill":
                    if first is None and (state.get("prefilled") or 0) > (state.get("reused_tokens") or 0):
                        first = round(1000 * (time.monotonic() - begin))
                    if dev.get("mem_total"):
                        available = dev["mem_total"] - dev["mem_used"]
                        free = available if free is None else min(free, available)
                time.sleep(.2)
            content = reply.result()["content"]
            t = telemetry()
            record = t["recent"][0]
            slots = [s["tokens"] for s in t["memory"]["sessions"]]
            row = {k: record[k] for k in ("prompt_tokens", "reused_tokens", "queue_ms", "prefill_ms", "ttft_ms")}
            row.update(index=i, slots=slots, first_progress_ms=first, min_free_bytes=free,
                       response_sha256=hashlib.sha256(json.dumps(content, sort_keys=True).encode()).hexdigest())
            print(json.dumps(row), file=out, flush=True)
            if i == 2 and row["reused_tokens"] < 50000:
                raise RuntimeError("the long prefix was not reused")
            if i == 3 and (sum(n >= 65000 for n in slots) < 2 or row["reused_tokens"]):
                raise RuntimeError("two full slots and a fresh fourth prompt are required")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("exe", type=Path)
    ap.add_argument("model", type=Path)
    ap.add_argument("output", type=Path, help="JSONL measurements, with a sibling .log for the server trace")
    ap.add_argument("--corpus", type=Path)
    ap.add_argument("--ctx", type=int, default=131072)
    ap.add_argument("--serve", nargs=argparse.REMAINDER, default=[], help="additional flyx serve arguments, last")
    args = ap.parse_args()
    folder = Path(__file__).resolve().parents[1] / "prompts"
    corpus = args.corpus.read_text(encoding="utf-8") if args.corpus else (
        "\n".join((folder / name).read_text(encoding="utf-8") for name in ("p512.txt", "prompt_6k.txt", "long.txt"))
        + "\n") * 5
    exe, model = args.exe.resolve(strict=True), args.model.resolve(strict=True)
    samples = list(prompts(exe, model, corpus))
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    key = secrets.token_hex(16)
    cmd = [exe, "serve", model, "--backend", "cuda", "--ctx", str(args.ctx), "-v", *args.serve,
           "--host", "127.0.0.1", "--port", str(port), "--no-browser", "--no-monitor", "--api-key", key]
    with tempfile.TemporaryDirectory() as tmp, args.output.open("w", encoding="utf-8") as out, \
            args.output.with_suffix(".server.log").open("wb") as log:
        env = dict(os.environ, APPDATA=tmp, LOCALAPPDATA=tmp, XDG_CONFIG_HOME=tmp, XDG_CACHE_HOME=tmp)
        process = subprocess.Popen(cmd, env=env, stdout=log, stderr=log)
        try:
            replay(process, f"http://127.0.0.1:{port}", key, samples, out)
        finally:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


if __name__ == "__main__":
    main()
