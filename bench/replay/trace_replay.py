# Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
"""Replay a recorded Claude Code trace as a fixed-length benchmark, and compare two builds' runs of it.

    # one run against a server that is up
    python -I bench/replay/trace_replay.py --trace trace.jsonl --url http://127.0.0.1:8080 --out run.jsonl
    # N runs a side, each on a fresh server, in ABBA order (A B B A A B B A ...); {port} is filled in
    python -I bench/replay/trace_replay.py --trace trace.jsonl --abba --runs 5 --out-dir ab/ \\
        --a-cmd "OLD/flyx serve MODEL --port {port}" --b-cmd "NEW/flyx serve MODEL --port {port}"
    # the verdict (also printed at the end of --abba): exit 1 if a reply differs, 2 if a metric regressed
    python -I bench/replay/trace_replay.py --compare ab/A ab/B [--aa-baseline aa/A aa/B] [--threshold-pct 1]

The trace is bench/replay/record_proxy.py's: a real session's /v1/messages requests in the order Claude Code sent them
(each turn's whole conversation, so a replay needs no model reply of its own).  Every request is sent again as
recorded (its headers in record_proxy.KEPT_HEADERS too — preserving real `thinking` and sampling parameters or model
defaults rather than forcing greedy `temperature: 0`) with these fields set, so that every run does the same realistic
work and gives the same reply token for token: "max_tokens" (--max-tokens, 128), "ignore_eos": true (flyx's: the reply
does not end at the model's end-of-sequence), "seed" (--seed, 42: fixed-seed sampled decoding reproduces identical
tokens across builds and drafters), and "stream": true (pass --greedy to force temperature 0, top_k 1).  --only-main-turns
replays the main turns alone (record_proxy's `kind`); count_tokens requests are sent as recorded, timed and checked
but not rewritten.

Each run writes JSONL: a line per turn (`turn_index`, `kind`, `ttft_ms` from sending the request to the first thinking,
text or tool event, `prefill_ms` and `decode_ms` as the engine timed them, read from the server's request log GET
/v1/requests by the reply's message id (`prefill_source` "engine"; where the log is off or out of reach, `prefill_ms`
is the TTFT and `decode_ms` the time after it: "client"), `decode_tok_s` (tokens after the first over decode_ms, as
flyx counts it), `e2e_ms`, `input_tokens`, `cached_tokens` (cache_read_input_tokens), `output_tokens`, `stop_reason`
and `reply_sha256`, a SHA-256 of the reply's thinking, text and tool calls (name and input) in order), then a `session`
line with the run's totals.  A fresh server a run (--abba) starts every run with empty caches; runs against one
--url server share its prefix cache, so a second run there measures warm turns.

--compare takes two run sets (a run file, a directory of them, or --abba's A/ and B/) and fails when any turn's
reply_sha256 differs, between the sides or between runs of one side (a speed change must not change a reply;
--allow-digest-diff reports it and goes on).  For each metric of the session totals (TTFT, prefill, e2e: lower is
better; decode tok/s: higher is better) it prints each side's median and IQR over its runs and B's change against A,
a regression where B is worse by more than max(noise floor, --threshold-pct).  The noise floor is an A/A comparison's
(--aa-baseline X Y: two run sets of one build, the relative difference of their medians; one set: its IQR over its
median), else 0.  The table is markdown, for a PR description.  Python stdlib only.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import shlex
import socket
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request

sys.path.insert(0, str(Path(__file__).resolve().parent))
from http_api import api_request  # noqa: E402
from record_proxy import KEPT_HEADERS  # noqa: E402

DEFAULT_MAX_TOKENS = 128
DEFAULT_SEED = 42
# The session metrics compared: (key, label, higher is better).
METRICS = (("ttft_ms", "TTFT total (ms)", False), ("prefill_ms", "prefill total (ms)", False),
           ("decode_tok_s", "decode tok/s", True), ("e2e_ms", "e2e total (ms)", False))


# ---------------------------------------------------------------------------------------------------------- trace


def read_jsonl(path):
    data = Path(path).read_bytes()
    # Windows PowerShell 5.1's redirection writes UTF-16.
    encoding = "utf-16" if data.startswith((b"\xff\xfe", b"\xfe\xff")) else "utf-8-sig"
    rows = []
    for number, line in enumerate(data.decode(encoding).splitlines(), start=1):
        if line.strip():
            try:
                rows.append(json.loads(line))
            except ValueError as exc:
                raise SystemExit(f"{path}:{number}: not JSON: {exc}")
    return rows


def load_trace(path, only_main=False, limit=0):
    """The trace's requests to replay, in the order they were sent."""
    turns = [r for r in read_jsonl(path) if isinstance(r.get("body"), dict)]
    turns.sort(key=lambda r: r["turn"])
    if only_main:
        turns = [r for r in turns if r.get("kind", "main") == "main"]
    if limit:
        turns = turns[:limit]
    return turns


def rewrite(body: dict, max_tokens: int, seed: int = DEFAULT_SEED, greedy: bool = False) -> dict:
    """A recorded Messages request as the benchmark sends it: fixed length, fixed seed, preserving realistic sampling
    and thinking settings (set greedy=True to override to temperature=0, top_k=1)."""
    out = copy.deepcopy(body)
    out.update(max_tokens=max_tokens, ignore_eos=True, stream=True, seed=seed)
    if greedy:
        out.update(temperature=0, top_k=1)
    return out


# ---------------------------------------------------------------------------------------------------------- replay


def reply_digest(blocks) -> str:
    """SHA-256 of a reply's content: each block's type and payload in order (tool ids are random: left out)."""
    canon = []
    for b in blocks:
        if b["type"] == "tool_use":
            canon.append(["tool_use", b.get("name", ""), b.get("input", "")])
        elif b["type"] in ("text", "thinking"):
            canon.append([b["type"], b.get(b["type"], "")])
    text = json.dumps(canon, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def stream_messages(url, path, body, headers):
    """Send one streamed Messages request: (blocks, usage, stop_reason, message_id, ttft_ms, e2e_ms)."""
    request = api_request(url, path, body)
    for name, value in headers.items():
        request.add_header(name, value)
    blocks, usage, stop_reason, message_id, first = [], {}, None, None, None
    started = time.perf_counter()
    with urllib.request.urlopen(request, timeout=3600) as response:
        for line in response:
            if not line.startswith(b"data:"):
                continue
            event = json.loads(line[5:])
            kind = event.get("type")
            if kind == "error":
                raise RuntimeError(f"stream failed: {event.get('error')}")
            if kind == "message_start":
                message = event.get("message") or {}
                message_id = message.get("id")
                usage.update(message.get("usage") or {})
            elif kind == "content_block_start":
                block = dict(event.get("content_block") or {})
                if block.get("type") == "tool_use":
                    block["input"] = ""  # the streamed partial_json, concatenated
                    if first is None:
                        first = time.perf_counter()
                blocks.append(block)
            elif kind == "content_block_delta":
                delta = event.get("delta") or {}
                field = {"text_delta": "text", "thinking_delta": "thinking",
                         "input_json_delta": "partial_json"}.get(delta.get("type"))
                if field is None or not blocks:
                    continue  # a signature_delta: no content
                piece = delta.get(field) or ""
                if piece and first is None:
                    first = time.perf_counter()
                block = blocks[-1]
                key = "input" if field == "partial_json" else field
                block[key] = block.get(key, "") + piece
            elif kind == "message_delta":
                stop_reason = (event.get("delta") or {}).get("stop_reason")
                usage.update(event.get("usage") or {})
    end = time.perf_counter()
    if stop_reason is None:
        raise RuntimeError("the stream ended before message_delta")
    ttft = (first if first is not None else end) - started
    return blocks, usage, stop_reason, message_id, ttft * 1000, (end - started) * 1000


def post_json(url, path, body, headers):
    request = api_request(url, path, body)
    for name, value in headers.items():
        request.add_header(name, value)
    started = time.perf_counter()
    with urllib.request.urlopen(request, timeout=600) as response:
        answer = json.load(response)
    return answer, (time.perf_counter() - started) * 1000


def engine_timing(url, message_id, wait_s=3.0):
    """The engine's timing of a request from the server's request log (GET /v1/requests), or None where the log is
    off, out of reach (an API key not given) or has not logged it.  The log takes a streamed request once its
    handler is done with it, a moment after the client has read the last event: polled for up to wait_s."""
    if not message_id:
        return None
    deadline = time.monotonic() + wait_s
    while True:
        try:
            with urllib.request.urlopen(api_request(url, "/v1/requests?limit=8"), timeout=30) as response:
                log = json.load(response)
        except (urllib.error.URLError, OSError, ValueError):
            return None
        if not log.get("enabled", True):
            return None
        for entry in log.get("requests", []):
            if entry.get("id") == message_id:
                return entry.get("timing")
        if time.monotonic() >= deadline:
            return None
        time.sleep(0.02)


def replay_turn(url, record, max_tokens, use_engine_timing=True, seed=DEFAULT_SEED, greedy=False):
    """One recorded request sent again: its metrics row."""
    headers = {k: v for k, v in (record.get("headers") or {}).items() if k in KEPT_HEADERS}
    path = record.get("path", "/v1/messages")
    row = {"type": "turn", "turn_index": record["turn"], "kind": record.get("kind", "main")}
    if path.endswith("/count_tokens"):
        answer, ms = post_json(url, path, record["body"], headers)
        text = json.dumps(answer, sort_keys=True, separators=(",", ":"))
        row.update(e2e_ms=round(ms, 3), input_tokens=answer.get("input_tokens", 0),
                   reply_sha256=hashlib.sha256(text.encode()).hexdigest())
        return row
    blocks, usage, stop, message_id, ttft, e2e = stream_messages(
        url, path, rewrite(record["body"], max_tokens, seed=seed, greedy=greedy), headers)
    output = int(usage.get("output_tokens", 0))
    timing = engine_timing(url, message_id) if use_engine_timing else None
    if timing and timing.get("prefill_ms") is not None:
        prefill, decode, source = float(timing["prefill_ms"]), float(timing.get("decode_ms") or 0), "engine"
        row["queue_ms"] = timing.get("queue_ms")
    else:
        prefill, decode, source = ttft, max(e2e - ttft, 0.0), "client"
    row.update(message_id=message_id, ttft_ms=round(ttft, 3), prefill_ms=round(prefill, 3), prefill_source=source,
               decode_ms=round(decode, 3),
               decode_tok_s=round((output - 1) * 1000 / decode, 3) if decode > 0 and output > 1 else None,
               e2e_ms=round(e2e, 3), input_tokens=int(usage.get("input_tokens", 0)),
               cached_tokens=int(usage.get("cache_read_input_tokens", 0)), output_tokens=output, stop_reason=stop,
               reply_sha256=reply_digest(blocks))
    return row


def session_totals(rows):
    """A run's totals over its generating turns (count_tokens requests left out)."""
    gen = [r for r in rows if r.get("type") == "turn" and "ttft_ms" in r]
    out_after_first = sum(max(r["output_tokens"] - 1, 0) for r in gen)
    decode_ms = sum(r["decode_ms"] for r in gen)
    return {"type": "session", "turns": len(gen), "requests": sum(1 for r in rows if r.get("type") == "turn"),
            "ttft_ms": round(sum(r["ttft_ms"] for r in gen), 3),
            "prefill_ms": round(sum(r["prefill_ms"] for r in gen), 3),
            "decode_ms": round(decode_ms, 3),
            "decode_tok_s": round(out_after_first * 1000 / decode_ms, 3) if decode_ms > 0 else None,
            "e2e_ms": round(sum(r["e2e_ms"] for r in rows if r.get("type") == "turn"), 3),
            "input_tokens": sum(r["input_tokens"] for r in gen),
            "cached_tokens": sum(r["cached_tokens"] for r in gen),
            "output_tokens": sum(r["output_tokens"] for r in gen),
            "prefill_source": sorted({r["prefill_source"] for r in gen})}


def replay(url, turns, max_tokens, out=None, run="run", use_engine_timing=True, quiet=False,
           seed=DEFAULT_SEED, greedy=False):
    """Replay the turns in order; each row (and the session line) written to `out` as it is made."""
    rows = []
    f = open(out, "w", encoding="utf-8", newline="\n") if out else None
    try:
        for record in turns:
            row = replay_turn(url, record, max_tokens, use_engine_timing, seed=seed, greedy=greedy)
            row["run"] = run
            rows.append(row)
            if f:
                f.write(json.dumps(row) + "\n")
                f.flush()
            if not quiet:
                print(json.dumps(row), flush=True)
        total = dict(session_totals(rows), run=run, max_tokens=max_tokens, seed=seed, greedy=greedy)
        if f:
            f.write(json.dumps(total) + "\n")
        if not quiet:
            print(json.dumps(total), flush=True)
    finally:
        if f:
            f.close()
    return rows, total


# ------------------------------------------------------------------------------------------------------------ ABBA


def abba_order(runs: int):
    """Which side each of 2 * runs runs is: A B B A A B B A ..., `runs` of each, so that a drift over time (a GPU
    warming, another program) falls on both sides alike."""
    return ["ABBA"[k % 4] for k in range(2 * runs)]


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def split_command(cmd: str, port: int):
    """A server command line, {port} filled in: a JSON list, or a string split as the platform's shell would."""
    cmd = cmd.strip()
    if cmd.startswith("["):
        return [str(part).replace("{port}", str(port)) for part in json.loads(cmd)]
    parts = shlex.split(cmd, posix=os.name != "nt")
    if os.name == "nt":
        parts = [p[1:-1] if len(p) > 1 and p[0] == p[-1] and p[0] in "\"'" else p for p in parts]
    return [p.replace("{port}", str(port)) for p in parts]


def wait_ready(url, proc, timeout_s):
    """Wait until the server serves a model (GET /v1/models lists one)."""
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"the server exited ({proc.returncode}) before it was ready")
        try:
            with urllib.request.urlopen(api_request(url, "/v1/models"), timeout=5) as response:
                if json.load(response).get("data"):
                    return
        except (urllib.error.URLError, OSError, ValueError):
            pass
        time.sleep(0.25)
    raise RuntimeError(f"the server was not ready within {timeout_s} s")


def stop_server(proc):
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


def run_abba(a):
    turns = load_trace(a.trace, a.only_main_turns, a.limit)
    if not turns:
        raise SystemExit(f"{a.trace}: no requests to replay")
    out_dir = Path(a.out_dir)
    commands = {"A": a.a_cmd, "B": a.b_cmd}
    counts = {"A": 0, "B": 0}
    for side in "AB":
        (out_dir / side).mkdir(parents=True, exist_ok=True)
    for k, side in enumerate(abba_order(a.runs)):
        n = counts[side]
        counts[side] += 1
        port = free_port()
        url = f"http://127.0.0.1:{port}"
        argv = split_command(commands[side], port)
        log = open(out_dir / side / f"server_{n:02d}.log", "wb")
        print(f"[{k + 1}/{2 * a.runs}] {side} run {n}: {' '.join(argv)}", flush=True)
        proc = subprocess.Popen(argv, stdout=log, stderr=subprocess.STDOUT)
        try:
            wait_ready(url, proc, a.ready_timeout)
            _, total = replay(url, turns, a.max_tokens, out_dir / side / f"run_{n:02d}.jsonl", f"{side}{n}",
                              not a.no_engine_timing, quiet=True, seed=a.seed, greedy=a.greedy)
            print(f"    {total['turns']} turns: TTFT {total['ttft_ms']:.0f} ms, prefill {total['prefill_ms']:.0f} ms,"
                  f" decode {total['decode_tok_s'] or 0:.1f} tok/s, e2e {total['e2e_ms']:.0f} ms", flush=True)
        finally:
            stop_server(proc)
            log.close()
    return compare_paths(out_dir / "A", out_dir / "B", a.aa_baseline, a.threshold_pct, a.allow_digest_diff)


# --------------------------------------------------------------------------------------------------------- compare


def load_runs(path):
    """{run: [rows]} from a run file or a directory of them (*.jsonl, server logs and others left alone)."""
    p = Path(path)
    files = sorted(p.glob("*.jsonl")) if p.is_dir() else [p]
    if not files:
        raise SystemExit(f"{path}: no run files (*.jsonl)")
    runs = {}
    for f in files:
        for row in read_jsonl(f):
            if row.get("type") in ("turn", "session"):
                runs.setdefault(f"{f.stem}:{row.get('run', 'run')}", []).append(row)
    for name, rows in list(runs.items()):
        if not any(r["type"] == "session" for r in rows):
            print(f"note: {name} has no session line (a run cut short?): left out")
            del runs[name]
    if not runs:
        raise SystemExit(f"{path}: no whole run")
    return runs


def session_of(rows):
    return next(r for r in rows if r["type"] == "session")


def quartiles(values):
    """(median, IQR) of a list; the IQR is 0 for fewer than two values."""
    if not values:
        return None, None
    med = statistics.median(values)
    if len(values) < 2:
        return med, 0.0
    q = statistics.quantiles(values, n=4, method="inclusive")
    return med, q[2] - q[0]


def metric_values(runs, key):
    return [session_of(rows)[key] for rows in runs.values() if session_of(rows).get(key) is not None]


def change_pct(base, cand, higher_better):
    """How much worse the candidate is, in percent of the base (negative: better)."""
    if not base:
        return 0.0
    return (base - cand) / base * 100 if higher_better else (cand - base) / base * 100


def noise_floor(aa_paths):
    """Per metric, the A/A noise in percent (the docstring's)."""
    if not aa_paths:
        return {key: 0.0 for key, _, _ in METRICS}
    sets = [load_runs(p) for p in aa_paths[:2]]
    out = {}
    for key, _, higher in METRICS:
        if len(sets) == 2:
            m0, _ = quartiles(metric_values(sets[0], key))
            m1, _ = quartiles(metric_values(sets[1], key))
            out[key] = abs(change_pct(m0, m1, higher)) if m0 and m1 is not None else 0.0
        else:
            med, iqr = quartiles(metric_values(sets[0], key))
            out[key] = iqr / med * 100 if med else 0.0
    return out


def digest_failures(base, cand):
    """Turns whose reply differs between any two runs of either side, or whose runs replayed other turns."""
    reference, fails = None, []
    for side, runs in (("A", base), ("B", cand)):
        for name, rows in runs.items():
            got = {r["turn_index"]: r.get("reply_sha256") for r in rows if r["type"] == "turn"}
            if reference is None:
                reference, ref_name = got, f"A {name}"
                continue
            if set(got) != set(reference):
                fails.append(f"{side} {name} replayed turns {sorted(set(got) ^ set(reference))} that {ref_name} did "
                             f"not (or the reverse)")
            for turn in sorted(set(got) & set(reference)):
                if got[turn] != reference[turn]:
                    fails.append(f"turn {turn}: {side} {name} reply {str(got[turn])[:12]} != {ref_name} "
                                 f"{str(reference[turn])[:12]}")
    return fails


def compare(base, cand, noise, threshold_pct=1.0, allow_digest_diff=False):
    """(exit code, markdown lines): 1 when a reply differs (unless allowed), else 2 when a metric regressed."""
    fails = digest_failures(base, cand)
    lines = [f"Replay A/B: A {len(base)} runs, B {len(cand)} runs, "
             f"{session_of(next(iter(base.values())))['turns']} generating turns a run", ""]
    lines.append("| metric | A median (IQR) | B median (IQR) | B vs A | threshold | verdict |")
    lines.append("|---|---|---|---|---|---|")
    regressed = []
    for key, label, higher in METRICS:
        ma, ia = quartiles(metric_values(base, key))
        mb, ib = quartiles(metric_values(cand, key))
        if ma is None or mb is None:
            lines.append(f"| {label} | - | - | - | - | not measured |")
            continue
        worse = change_pct(ma, mb, higher)
        limit = max(noise.get(key, 0.0), threshold_pct)
        verdict = "REGRESSION" if worse > limit else "improvement" if worse < -limit else "within noise"
        if verdict == "REGRESSION":
            regressed.append(label)
        shown = (mb - ma) / ma * 100 if ma else 0.0
        lines.append(f"| {label} | {ma:.1f} ({ia:.1f}) | {mb:.1f} ({ib:.1f}) | {shown:+.2f}% | +/-{limit:.2f}% | "
                     f"{verdict} |")
    lines.append("")
    total = sum(1 for rows in list(base.values()) + list(cand.values()) for r in rows if r["type"] == "turn")
    if fails:
        lines.append(f"Replies: **DIFFER** ({len(fails)} differences over {total} replayed requests"
                     f"{'; allowed by --allow-digest-diff' if allow_digest_diff else ''})")
        lines.extend(f"- {f}" for f in fails[:20])
        if len(fails) > 20:
            lines.append(f"- ... {len(fails) - 20} more")
    else:
        lines.append(f"Replies: identical (reply_sha256 of all {total} replayed requests over both sides)")
    sources = sorted({s for runs in (base, cand) for rows in runs.values() for s in session_of(rows)["prefill_source"]})
    lines.append(f"Prefill timed by: {', '.join(sources) or '-'}; noise floor: "
                 + ", ".join(f"{label} {noise.get(key, 0):.2f}%" for key, label, _ in METRICS))
    if fails and not allow_digest_diff:
        lines.append("FAIL: replies differ")
        return 1, lines
    if regressed:
        lines.append("FAIL: regression in " + ", ".join(regressed))
        return 2, lines
    lines.append("PASS")
    return 0, lines


def compare_paths(base, cand, aa_paths=None, threshold_pct=1.0, allow_digest_diff=False):
    code, lines = compare(load_runs(base), load_runs(cand), noise_floor(aa_paths), threshold_pct, allow_digest_diff)
    print("\n".join(lines), flush=True)
    return code


# ------------------------------------------------------------------------------------------------------------ main


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--trace", help="record_proxy.py's trace (JSONL)")
    ap.add_argument("--url", help="replay once against this server")
    ap.add_argument("--out", help="the run's JSONL (with --url)")
    ap.add_argument("--abba", action="store_true", help="2 x --runs runs on fresh servers, ABBA order")
    ap.add_argument("--a-cmd", help="side A's server command ({port} is filled in; a string or a JSON list)")
    ap.add_argument("--b-cmd", help="side B's server command")
    ap.add_argument("--runs", type=int, default=5, help="runs a side (--abba; default 5)")
    ap.add_argument("--out-dir", help="--abba's output: A/run_NN.jsonl, B/run_NN.jsonl and the servers' logs")
    ap.add_argument("--ready-timeout", type=float, default=900, help="seconds a server may take to load (900)")
    ap.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS,
                    help=f"tokens every reply runs to (ignore_eos; default {DEFAULT_MAX_TOKENS})")
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED,
                    help=f"fixed RNG seed for realistic sampled replay (default {DEFAULT_SEED})")
    ap.add_argument("--greedy", action="store_true",
                    help="override sampling to greedy (temperature=0, top_k=1) instead of keeping recorded/default sampling")
    ap.add_argument("--only-main-turns", action="store_true", help="replay the main turns alone")
    ap.add_argument("--limit", type=int, default=0, help="the first N requests only")
    ap.add_argument("--no-engine-timing", action="store_true",
                    help="time prefill by TTFT and decode by the client, without reading the request log")
    ap.add_argument("--compare", nargs=2, metavar=("BASELINE", "CANDIDATE"),
                    help="compare two run sets (a run file or a directory of them)")
    ap.add_argument("--aa-baseline", nargs="+", metavar="RUNS",
                    help="A/A run sets of one build for the noise floor (one or two)")
    ap.add_argument("--threshold-pct", type=float, default=1.0,
                    help="the smallest change called a regression, in percent (default 1.0)")
    ap.add_argument("--allow-digest-diff", action="store_true", help="report differing replies without failing")
    a = ap.parse_args(argv)
    if a.compare:
        return compare_paths(a.compare[0], a.compare[1], a.aa_baseline, a.threshold_pct, a.allow_digest_diff)
    if not a.trace:
        ap.error("--trace is required (or --compare)")
    if a.max_tokens < 1:
        ap.error("--max-tokens must be at least 1")
    if a.abba:
        if not (a.a_cmd and a.b_cmd and a.out_dir):
            ap.error("--abba needs --a-cmd, --b-cmd and --out-dir")
        if a.runs < 1:
            ap.error("--runs must be at least 1")
        return run_abba(a)
    if not a.url:
        ap.error("give --url (one run), --abba or --compare")
    turns = load_trace(a.trace, a.only_main_turns, a.limit)
    if not turns:
        raise SystemExit(f"{a.trace}: no requests to replay")
    replay(a.url, turns, a.max_tokens, a.out, "run", not a.no_engine_timing, seed=a.seed, greedy=a.greedy)
    return 0


if __name__ == "__main__":
    sys.exit(main())
