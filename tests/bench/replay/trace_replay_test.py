# Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
"""bench/replay/trace_replay.py against a stand-in Messages server (no model): every replayed request rewritten to a
fixed-length seeded stream (max_tokens, ignore_eos, fixed seed, stream — keeping recorded/default sampling and thinking,
with optional --greedy) with its kept headers; TTFT from
the stream, prefill and decode from the request log by message id (or the client's clock without it); the same reply
digest run after run, another reply's digest told apart; --only-main-turns; ABBA order and runs on spawned servers;
and the comparator's verdicts: identical replies pass, a differing one fails (exit 1) unless allowed, a slower side B
is a regression (exit 2) unless an A/A noise floor covers it."""
from pathlib import Path
import contextlib
import io
import json
import shutil
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[2] / "bench" / "replay"))
import mock_messages_server  # noqa: E402
import trace_replay  # noqa: E402

TOOLS = [{"name": "lookup", "input_schema": {"type": "object"}}]


def trace_rows():
    conversation = [{"role": "user", "content": "fix the bug"}]
    return [
        {"turn": 0, "kind": "main", "path": "/v1/messages",
         "headers": {"x-claude-code-session-id": "s1", "x-claude-code-request-class": "main"},
         "body": {"model": "m", "max_tokens": 32000, "stream": True, "temperature": 1, "top_p": 0.95,
                  "thinking": {"type": "adaptive"}, "messages": conversation, "tools": TOOLS}},
        {"turn": 1, "kind": "auxiliary", "path": "/v1/messages", "headers": {},
         "body": {"model": "m", "max_tokens": 512, "messages": [{"role": "user", "content": "title?"}]}},
        {"turn": 2, "kind": "count_tokens", "path": "/v1/messages/count_tokens", "headers": {},
         "body": {"model": "m", "messages": conversation}},
        {"turn": 3, "kind": "main", "path": "/v1/messages",
         "headers": {"x-claude-code-session-id": "s1", "authorization": "Bearer must-not-be-sent"},
         "body": {"model": "m", "max_tokens": 32000, "stream": True, "tools": TOOLS,
                  "messages": conversation + [{"role": "assistant", "content": "ok"},
                                              {"role": "user", "content": "go on"}]}},
    ]


def write_trace(path, rows):
    # Out of order on purpose: a record is written when its response ends.
    path.write_text("\n".join(json.dumps(r) for r in reversed(rows)) + "\n", encoding="utf-8")


def write_run(path, run, digests, ttft, prefill, decode_tok_s, e2e):
    rows = [{"type": "turn", "run": run, "turn_index": i, "kind": "main", "reply_sha256": d, "ttft_ms": ttft,
             "prefill_ms": prefill, "prefill_source": "engine", "decode_ms": 100.0, "e2e_ms": e2e,
             "input_tokens": 10, "cached_tokens": 0, "output_tokens": 8} for i, d in enumerate(digests)]
    rows.append({"type": "session", "run": run, "turns": len(digests), "ttft_ms": ttft * len(digests),
                 "prefill_ms": prefill * len(digests), "decode_tok_s": decode_tok_s, "e2e_ms": e2e * len(digests),
                 "prefill_source": ["engine"]})
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")


def compare_code(*argv):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        code = trace_replay.main(["--compare", *argv])
    return code, out.getvalue()


def test_replay(tmp: Path):
    server = mock_messages_server.start(delay_ms=30)
    trace = tmp / "trace.jsonl"
    write_trace(trace, trace_rows())
    turns = trace_replay.load_trace(trace)
    assert [t["turn"] for t in turns] == [0, 1, 2, 3]
    rows, total = trace_replay.replay(server.url, turns, 16, tmp / "run.jsonl", quiet=True)
    sent = server.seen
    assert [s["path"] for s in sent] == ["/v1/messages", "/v1/messages", "/v1/messages/count_tokens", "/v1/messages"]
    for s in (sent[0], sent[1], sent[3]):
        b = s["body"]
        assert (b["max_tokens"], b["ignore_eos"], b["seed"], b["stream"]) == (16, True, 42, True), b
    assert sent[0]["body"]["temperature"] == 1 and sent[0]["body"]["top_p"] == 0.95
    assert "temperature" not in sent[3]["body"] and "top_k" not in sent[3]["body"]
    assert sent[0]["body"]["thinking"] == {"type": "adaptive"} and sent[0]["body"]["tools"] == TOOLS
    assert sent[2]["body"] == trace_rows()[2]["body"], "a count is sent as recorded"
    assert sent[0]["headers"]["x-claude-code-session-id"] == "s1"
    assert sent[0]["headers"]["x-claude-code-request-class"] == "main"
    assert "must-not-be-sent" not in json.dumps(sent[3]["headers"]), sent[3]["headers"]
    main = rows[0]
    assert main["output_tokens"] == 16 and main["stop_reason"] == "max_tokens", main
    assert main["ttft_ms"] >= 30 and main["e2e_ms"] > main["ttft_ms"], main
    assert main["prefill_source"] == "engine" and main["prefill_ms"] >= 25, main
    assert main["decode_ms"] == 16.0 and abs(main["decode_tok_s"] - 15 * 1000 / 16) < 1e-6, main
    assert main["cached_tokens"] == 1 and main["input_tokens"] == 101, main
    assert rows[2]["kind"] == "count_tokens" and "ttft_ms" not in rows[2] and rows[2]["input_tokens"] > 0, rows[2]
    assert total["turns"] == 3 and total["requests"] == 4 and total["output_tokens"] == 48, total
    lines = [json.loads(l) for l in (tmp / "run.jsonl").read_text(encoding="utf-8").splitlines()]
    assert lines[-1]["type"] == "session" and len(lines) == 5, lines

    # Again: the same digests; another reply (a server whose replies differ) another digest.
    again, _ = trace_replay.replay(server.url, turns, 16, quiet=True)
    assert [r["reply_sha256"] for r in again] == [r["reply_sha256"] for r in rows]
    assert rows[0]["reply_sha256"] != rows[3]["reply_sha256"], "two turns, two replies"
    other = mock_messages_server.start(delay_ms=1, salt="other build")
    changed, _ = trace_replay.replay(other.url, turns, 16, quiet=True)
    assert changed[0]["reply_sha256"] != rows[0]["reply_sha256"]
    other.shutdown()

    # Without the request log's timing: the client's clock.
    plain, _ = trace_replay.replay(server.url, turns[:1], 8, quiet=True, use_engine_timing=False)
    assert plain[0]["prefill_source"] == "client" and plain[0]["prefill_ms"] == plain[0]["ttft_ms"], plain
    assert plain[0]["output_tokens"] == 8

    only_main = trace_replay.load_trace(trace, only_main=True)
    assert [t["turn"] for t in only_main] == [0, 3]
    server.shutdown()


def test_digest_of_blocks():
    d = trace_replay.reply_digest
    text = [{"type": "text", "text": "a"}]
    assert d(text) == d([{"type": "text", "text": "a"}])
    assert d(text) != d([{"type": "text", "text": "b"}])
    assert d(text) != d([{"type": "thinking", "thinking": "a"}]), "the block's type counts"
    tool = {"type": "tool_use", "name": "f", "input": "{}"}
    assert d([dict(tool, id="toolu_1")]) == d([dict(tool, id="toolu_2")]), "tool ids are random: left out"


def test_abba(tmp: Path):
    assert trace_replay.abba_order(3) == list("ABBAAB")
    assert trace_replay.abba_order(5).count("A") == 5
    trace = tmp / "trace.jsonl"
    write_trace(trace, trace_rows())
    mock = str(HERE / "mock_messages_server.py")
    cmd = json.dumps([sys.executable, mock, "--port", "{port}", "--delay-ms", "5"])
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        code = trace_replay.main(["--trace", str(trace), "--abba", "--runs", "2", "--max-tokens", "8",
                                  "--only-main-turns", "--out-dir", str(tmp / "ab"), "--a-cmd", cmd, "--b-cmd", cmd,
                                  "--threshold-pct", "1000"])
    text = out.getvalue()
    assert code == 0, text
    assert "Replies: identical" in text and "PASS" in text, text
    for side in "AB":
        runs = sorted((tmp / "ab" / side).glob("run_*.jsonl"))
        assert len(runs) == 2, runs
        rows = trace_replay.read_jsonl(runs[0])
        assert [r["turn_index"] for r in rows if r["type"] == "turn"] == [0, 3], rows
    assert text.index("1/4] A") < text.index("2/4] B") < text.index("3/4] B") < text.index("4/4] A"), text

    salted = json.dumps([sys.executable, mock, "--port", "{port}", "--delay-ms", "5", "--salt", "x"])
    with contextlib.redirect_stdout(io.StringIO()):
        code = trace_replay.main(["--trace", str(trace), "--abba", "--runs", "1", "--max-tokens", "4",
                                  "--only-main-turns", "--out-dir", str(tmp / "ab2"), "--a-cmd", cmd,
                                  "--b-cmd", salted])
    assert code == 1, "side B's replies differ"


def test_compare(tmp: Path):
    a, b, slow, other, aa = (tmp / name for name in ("a", "b", "slow", "other", "aa"))
    for n in range(5):
        jitter = (n - 2) * 0.2  # +-0.4% around the median
        write_run(a / f"run_{n}.jsonl", f"A{n}", ["d0", "d1"], 100 + jitter, 80 + jitter, 50.0 - jitter / 10, 500)
        write_run(b / f"run_{n}.jsonl", f"B{n}", ["d0", "d1"], 100.1 + jitter, 80, 50.0, 500 + jitter)
        write_run(slow / f"run_{n}.jsonl", f"S{n}", ["d0", "d1"], 110 + jitter, 88, 45.0, 550)
        write_run(other / f"run_{n}.jsonl", f"O{n}", ["d0", "dX" if n == 3 else "d1"], 100, 80, 50.0, 500)
        write_run(aa / "x" / f"run_{n}.jsonl", f"X{n}", ["d0", "d1"], 100, 80, 50.0, 500)
        write_run(aa / "y" / f"run_{n}.jsonl", f"Y{n}", ["d0", "d1"], 112, 90, 44.0, 560)

    code, text = compare_code(str(a), str(b))
    assert code == 0 and "PASS" in text and "Replies: identical" in text, text
    assert "| TTFT total (ms) |" in text and "within noise" in text, text

    code, text = compare_code(str(a), str(slow))
    assert code == 2 and "REGRESSION" in text and "decode tok/s" in text.split("FAIL: regression in")[1], text

    code, text = compare_code(str(a), str(other))
    assert code == 1 and "DIFFER" in text and "turn 1" in text, text
    code, text = compare_code(str(a), str(other), "--allow-digest-diff")
    assert code == 0 and "allowed by --allow-digest-diff" in text, text

    # A/A noise of ~12% (two runs sets of one build) covers B's 10%.
    code, text = compare_code(str(a), str(slow), "--aa-baseline", str(aa / "x"), str(aa / "y"))
    assert code == 0 and "REGRESSION" not in text, text
    code, text = compare_code(str(a), str(slow), "--threshold-pct", "20")
    assert code == 0, text
    # One run file against a directory; a single A/A set gives its IQR as the floor.
    code, text = compare_code(str(a / "run_0.jsonl"), str(b), "--aa-baseline", str(a))
    assert code == 0, text

    med, iqr = trace_replay.quartiles([1, 2, 3, 4, 5])
    assert med == 3 and iqr == 2, (med, iqr)
    assert trace_replay.change_pct(100, 110, higher_better=False) == 10
    assert trace_replay.change_pct(50, 45, higher_better=True) == 10


def test_rewrite():
    body = {"max_tokens": 32000, "temperature": 1, "thinking": {"type": "adaptive"}, "stream": False, "messages": []}
    out = trace_replay.rewrite(body, 64)
    assert out == {"max_tokens": 64, "temperature": 1, "thinking": {"type": "adaptive"}, "stream": True,
                   "messages": [], "ignore_eos": True, "seed": 42}, out
    out_greedy = trace_replay.rewrite(body, 64, seed=7, greedy=True)
    assert out_greedy == {"max_tokens": 64, "temperature": 0, "top_k": 1, "thinking": {"type": "adaptive"},
                          "stream": True, "messages": [], "ignore_eos": True, "seed": 7}, out_greedy
    assert body["max_tokens"] == 32000, "the recorded body is left as it was"


@contextlib.contextmanager
def scratch_dir():
    """A temporary directory, removed once no process holds its files.  test_abba's servers are this interpreter, and
    on Windows a venv's python.exe is a launcher that runs the interpreter as its child, in a job that ends the child as
    the launcher ends: a moment after stop_server's wait on the launcher, the child still holds its server log, and an
    immediate removal failed (WinError 32) one run in a few."""
    tmp = tempfile.mkdtemp()
    try:
        yield Path(tmp)
    finally:
        for wait in (0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 4.0, None):
            try:
                shutil.rmtree(tmp)
                break
            except PermissionError:
                if wait is None:
                    raise
                time.sleep(wait)


if __name__ == "__main__":
    test_rewrite()
    test_digest_of_blocks()
    with scratch_dir() as tmp:
        test_replay(tmp)
    with scratch_dir() as tmp:
        test_compare(tmp)
    with scratch_dir() as tmp:
        test_abba(tmp)
    print("trace_replay_test: PASSED")
