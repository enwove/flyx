# Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
"""bench/ab/rounds_by_kind.py on records made up here: a record's rounds by what they were (plain decoding's, a
drafter's by the drafts it verified whichever plan the chooser launched it as, a lookup round's), each kind's share,
mean and median time from the gaps of "trace_ms", a reply's first rounds left out, the steady rate; several records
priced at the costs they share; two drafters told apart; a record without the fields refused.

    python tests/bench/ab/rounds_by_kind_test.py
"""
from __future__ import annotations

import contextlib
import copy
import io
import json
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "bench", "ab"))
sys.path.insert(0, os.path.join(HERE, "..", "..", "common"))

import rounds_by_kind  # noqa: E402
from check import check, finish  # noqa: E402

# The rounds a load offers: plain decoding's, a drafter's chains of 1, 2 and 3 drafts.
ROUNDS = {"rounds": ["0", "dspark 1", "dspark 2", "dspark 3"], "widths": [0, 1, 2, 3], "round_drafters": [-1, 0, 0, 0]}


def prompt(i, steps):
    """steps: (tokens, accepted, the round it was, drafts verified, ms the round took)."""
    at, trace, ms = 0.0, [], []
    for tokens, accepted, which, verified, took in steps:
        at += took
        trace.append([tokens, accepted, 0, which, verified])
        ms.append(round(at, 3))
    return {"i": i, "trace": trace, "trace_ms": ms}


def record(scale=1.0, plain_rounds=1):
    # Three rounds a reply pays its first use in (left out), then: plain rounds, an adaptive round launched as the
    # chain of 3 that verified 1 draft, one launched as the chain of 1 that verified 1, a chain of 3, a lookup of 7.
    steps = [(1, 0, 0, 0, 60.0), (2, 1, 1, 1, 9.0), (2, 1, 1, 1, 9.0)]
    steps += [(1, 0, 0, 0, 5.0 * scale)] * plain_rounds
    steps += [(2, 1, 3, 1, 6.0 * scale), (1, 0, 1, 1, 7.0 * scale), (4, 3, 3, 3, 8.0 * scale),
              (8, 7, -1, 7, 10.0 * scale)]
    return {**ROUNDS, "prompts": [prompt(0, steps), prompt(1, steps)]}


def run(records, *flags, call=rounds_by_kind.main):
    with tempfile.TemporaryDirectory() as d:
        paths = []
        for k, rec in enumerate(records):
            paths.append(os.path.join(d, f"run{k}.json"))
            with open(paths[-1], "w", encoding="utf-8") as f:
                json.dump(rec, f)
        out = io.StringIO()
        try:
            with contextlib.redirect_stdout(out):
                got = call(paths + list(flags)) if call is rounds_by_kind.main else call(paths, *flags)
        except SystemExit as e:
            return str(e), out.getvalue()
        return got, out.getvalue()


rows, _ = run([record()], 3, call=rounds_by_kind.summarize)
name, rate, per_round, tok_round, n, kinds, priced = rows[0]
check(name == "run0" and n == 10 and priced is None, "one record: its rounds past each reply's third, no shared costs",
      (name, n, priced))
check(sorted(kinds) == ["1 drafts", "3 drafts", "lookup 7", "plain"],
      "the kinds: plain decoding's, a drafter's by the drafts verified, a lookup round's", sorted(kinds))
check(kinds["1 drafts"][0] == 4 and abs(kinds["1 drafts"][1] - 6.5) < 1e-9 and abs(kinds["1 drafts"][2] - 6.5) < 1e-9,
      "an adaptive round counts by the drafts it verified, whichever chain the chooser launched it as",
      kinds["1 drafts"])
check(kinds["plain"] == (2, 5.0, 5.0) and kinds["3 drafts"][0] == 2 and kinds["lookup 7"] == (2, 10.0, 10.0),
      "each kind's count, mean and median of the gaps between the host's reads", kinds)
check(abs(rate - 1000.0 * 32 / 72.0) < 1e-6 and abs(per_round - 7.2) < 1e-9 and abs(tok_round - 3.2) < 1e-9,
      "the steady rate: those rounds' tokens over their time", (rate, per_round, tok_round))

rows, _ = run([record()], 0, call=rounds_by_kind.summarize)
check(rows[0][4] == 16 and abs(rows[0][5]["plain"][1] - (60.0 + 5.0) / 2) < 1e-9,
      "--skip 0 counts a reply's first round, with what a fresh session pays in it", rows[0][5]["plain"])

# Two runs of one build: the second took two more plain rounds a reply, on a device 10% slower.
rows, _ = run([record(), record(1.1, plain_rounds=3)], 3, call=rounds_by_kind.summarize)
a, b = rows
check(a[6] is not None and b[6] is not None and abs(a[1] / b[1] - a[6] / b[6]) > 0.05,
      "several records: each priced at the costs they share", (a[1], b[1], a[6], b[6]))
shared = {"plain": (2 * 5.0 + 6 * 5.5) / 8, "1": (4 * 6.5 + 4 * 7.15) / 8, "3": 8.4, "7": 10.5}
want_a = 1000.0 * 32 / (2 * shared["plain"] + 4 * shared["1"] + 2 * shared["3"] + 2 * shared["7"])
want_b = 1000.0 * 36 / (6 * shared["plain"] + 4 * shared["1"] + 2 * shared["3"] + 2 * shared["7"])
check(abs(a[6] - want_a) < 1e-6 and abs(b[6] - want_b) < 1e-6,
      "at shared costs a run differs by the rounds it took alone, not by its device's speed",
      (a[6], want_a, b[6], want_b))

code, out = run([record(), record(1.1, plain_rounds=3)])
lines = out.splitlines()
check(code == 0 and len(lines) == 4 and "plain" in lines[1] and lines[1].index("plain") < lines[1].index("1 drafts")
      < lines[1].index("3 drafts") < lines[1].index("lookup 7"),
      "the table: a line a record, plain decoding's rounds first, then the drafter's by drafts, then lookup rounds",
      out)
check(" 20.0%   5.000 /  5.000" in lines[2] and " 42.9%" in lines[3], "a kind's share of the rounds, mean / median",
      out)

two = record()
two.update(rounds=["0", "mtp 1", "dflash2 3", "dflash2 1"], widths=[0, 1, 3, 1], round_drafters=[-1, 0, 1, 1])
for p in two["prompts"]:
    for step in p["trace"]:
        step[3] = {0: 0, 1: 1, 3: 2, -1: -1}[step[3]]
rows, _ = run([two], 3, call=rounds_by_kind.summarize)
check(sorted(rows[0][5]) == ["drafter 0: 1", "drafter 1: 1", "drafter 1: 3", "lookup 7", "plain"],
      "two drafters: a kind names its drafter", sorted(rows[0][5]))

for what, spoil, said in (
        ("no \"trace_ms\"", lambda r: [p.pop("trace_ms") for p in r["prompts"]], "no \"trace_ms\""),
        ("a trace entry of four fields", lambda r: r["prompts"][1]["trace"][4].pop(), "without its drafts verified"),
        ("no \"round_drafters\"", lambda r: r.pop("round_drafters"), "no \"round_drafters\"")):
    bad = copy.deepcopy(record())
    spoil(bad)
    code, _ = run([bad])
    check(isinstance(code, str) and said in code, f"a record with {what} is refused, saying so", code)

sys.exit(finish("rounds_by_kind_test"))
