# Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
"""flyx bench --prompts per-request controls (CPU-only side lane): each line's optional
"prefill_chunk" (1..INT_MAX, this request's prefill width through the same forced-width path as
--prefill-chunk) and "prefix_reuse" (bool, default true; false prefills from token 0) are parsed
with line numbers like "ids"/"question", recorded per prompt, and bad values are refused before
any prompt runs.

    python tests/apps/flyx-cli/bench_per_request_width_test.py FLYX ASSETS TEMPLATE
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "common"))

from check import check, finish  # noqa: E402

FLYX, ASSETS, TEMPLATE = sys.argv[1:4]
MODEL = os.path.join(ASSETS, "tiny.flyx")
QUESTION = "What is 2 + 3?"


def flyx(*args):
    return subprocess.run([FLYX, *args], capture_output=True, text=True, encoding="utf8")


with tempfile.TemporaryDirectory() as tmp:
    # Valid: omitted defaults, valid overrides on each prompt kind, alternating widths in one process.
    good = os.path.join(tmp, "good.jsonl")
    with open(good, "w", encoding="utf-8") as f:
        f.write(json.dumps({"question": QUESTION}) + "\n")
        f.write(json.dumps({"question": QUESTION, "prefill_chunk": 32}) + "\n")
        f.write(json.dumps({"question": QUESTION, "prefill_chunk": 64, "prefix_reuse": False}) + "\n")
        f.write(json.dumps({"ids": [1, 5, 6, 7], "prefill_chunk": 32, "prefix_reuse": True}) + "\n")
        f.write(
            json.dumps(
                {
                    "messages": [{"role": "user", "content": QUESTION}],
                    "prefill_chunk": 64,
                }
            )
            + "\n"
        )
    out = os.path.join(tmp, "good.json")
    r = flyx("bench", MODEL, "--prompts", good, "--backend", "cpu_ref", "--chat-template", TEMPLATE,
             "-n", "8", "--json", out)
    check(r.returncode == 0, "valid per-request controls run", r.stderr)
    rec = json.load(open(out, encoding="utf8"))
    ps = rec["prompts"]
    check([p["i"] for p in ps] == [0, 1, 2, 3, 4], "five prompts in order", [p["i"] for p in ps])
    # The record carries each request's controls (0/omitted -> the load width; here the load is automatic
    # since no --prefill-chunk was given, so an omitted width records the engine's width).
    check(ps[1].get("prefill_chunk") == 32, "prompt 1 records its forced width", ps[1].get("prefill_chunk"))
    check(ps[2].get("prefill_chunk") == 64, "prompt 2 records its forced width", ps[2].get("prefill_chunk"))
    check(ps[2].get("prefix_reuse") is False, "prompt 2 records prefix_reuse=false", ps[2].get("prefix_reuse"))
    check(ps[3].get("prefill_chunk") == 32 and ps[3].get("prefix_reuse") is True,
          "ids prompt records both controls", (ps[3].get("prefill_chunk"), ps[3].get("prefix_reuse")))
    check(ps[4].get("prefill_chunk") == 64, "messages prompt records its forced width",
          ps[4].get("prefill_chunk"))
    check(ps[0].get("prefix_reuse") is True, "omitted prefix_reuse defaults to true",
          ps[0].get("prefix_reuse"))

    shared_out = os.path.join(tmp, "shared.json")
    r = flyx("bench", MODEL, "--prompts", good, "--reuse-session", "--backend", "cpu_ref",
             "--chat-template", TEMPLATE, "-n", "8", "--json", shared_out)
    check(r.returncode == 0, "prompt set runs in a reused session", r.stderr)
    if r.returncode == 0:
        with open(shared_out, encoding="utf8") as f:
            check(len(json.load(f)["prompts"]) == 5, "one session completes every request")

    def refused(path, line, why):
        r = flyx("bench", MODEL, "--prompts", path, "--backend", "cpu_ref", "-n", "4")
        check(r.returncode != 0 and f"line {line}:" in r.stderr and " | prompt " not in r.stderr,
              f"{why}: refused by its line before any prompt runs", r.stderr)

    # Invalid types and out-of-range values fail with line numbers, like "ids"/"question".
    for name, obj, line, why in [
        ("chunk_zero", {"question": QUESTION, "prefill_chunk": 0}, 2, '"prefill_chunk" 0'),
        ("chunk_neg", {"question": QUESTION, "prefill_chunk": -8}, 2, '"prefill_chunk" negative'),
        ("chunk_float", {"question": QUESTION, "prefill_chunk": 1.5}, 2, '"prefill_chunk" float'),
        ("chunk_str", {"question": QUESTION, "prefill_chunk": "32"}, 2, '"prefill_chunk" string'),
        ("chunk_null", {"question": QUESTION, "prefill_chunk": None}, 2, '"prefill_chunk" null'),
        ("reuse_str", {"question": QUESTION, "prefix_reuse": "false"}, 2, '"prefix_reuse" string'),
        ("reuse_int", {"question": QUESTION, "prefix_reuse": 0}, 2, '"prefix_reuse" int'),
        ("reuse_null", {"question": QUESTION, "prefix_reuse": None}, 2, '"prefix_reuse" null'),
    ]:
        bad = os.path.join(tmp, name + ".jsonl")
        with open(bad, "w", encoding="utf8") as f:
            f.write(json.dumps({"question": QUESTION}) + "\n" + json.dumps(obj) + "\n")
        refused(bad, line, why)

    # Valid prompt with a bad second line: the first never runs (checked before the first runs).
    mixed = os.path.join(tmp, "mixed.jsonl")
    with open(mixed, "w", encoding="utf8") as f:
        f.write(json.dumps({"question": QUESTION, "prefill_chunk": 32}) + "\n")
        f.write(json.dumps({"question": QUESTION, "prefill_chunk": 0}) + "\n")
    refused(mixed, 2, "a bad per-request width on line 2")

sys.exit(finish("bench_per_request_width_test"))
