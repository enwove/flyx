# Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
"""`flyx bench --prompts --json` records side by side: each record's rounds by what they were (plain decoding's, a
drafter's by the drafts it verified, a lookup round's by its drafts), their share, mean and median time, and the
record's steady rate.

    python -I bench/ab/rounds_by_kind.py RECORD.json [RECORD.json ...] [--skip N]

A round's time is the time from the host having the round before it to the host having it (the record's "trace_ms"):
with two rounds in flight that is the device's time for the round.  The first N rounds of every reply are left out
(--skip, default 3): a fresh session's first rounds hold what it pays once (its checkpoint slot's first use, its round
graphs' capture), which `flyx bench --prompts`, opening a session a prompt, has in every reply and a server's kept
session has once.  A record's steady rate is the tokens of the rounds counted over their time.

With several records, each record's rate again with every kind of round priced at its mean over all the records
("at shared costs"): what the rounds a policy took are worth, apart from how fast the device ran them in that run
(a default policy's runs of one build differ in the rounds they take; a device's rounds drift over a job).

A record without "trace_ms", "round_drafters" or a trace entry's fifth field (the drafts verified) is refused.
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import statistics
import sys

PLAIN = "plain"


def kind_of(rec, step):
    """A round's kind from its trace entry [tokens, accepted, last a draft, the round it was, drafts verified]."""
    which, verified = step[3], step[4]
    if which == -1:
        return f"lookup {verified}"
    drafter = rec["round_drafters"][which]
    if drafter < 0:
        return PLAIN
    several = len({d for d in rec["round_drafters"] if d >= 0}) > 1
    return f"drafter {drafter}: {verified}" if several else f"{verified} drafts"


def order_of(kind):
    """Plain decoding's first, then the drafters' by drafts, then the lookup rounds'."""
    words = kind.replace(":", "").split()
    group = 0 if kind == PLAIN else 2 if words[0] == "lookup" else 1
    return (group, [int(w) for w in words if w.isdigit()])


def rounds_of(path, skip):
    """(record, {kind: [ms]}, {kind: tokens}) over the rounds past each reply's first `skip`."""
    with open(path, encoding="utf-8") as f:
        rec = json.load(f)
    for key in ("round_drafters", "prompts"):
        if key not in rec:
            raise SystemExit(f"{path}: no \"{key}\" (not a `flyx bench --prompts --json` record of this build)")
    ms, tokens = collections.defaultdict(list), collections.defaultdict(int)
    for p in rec["prompts"]:
        if "trace_ms" not in p or len(p["trace_ms"]) != len(p["trace"]):
            raise SystemExit(f"{path}: prompt {p.get('i')} has no \"trace_ms\" of its rounds")
        before = 0.0
        for k, (step, at) in enumerate(zip(p["trace"], p["trace_ms"])):
            if len(step) < 5:
                raise SystemExit(f"{path}: prompt {p.get('i')}: a round without its drafts verified")
            took, before = at - before, at
            if k < skip:
                continue
            kind = kind_of(rec, step)
            ms[kind].append(took)
            tokens[kind] += step[0]
    return rec, ms, tokens


def summarize(paths, skip):
    """One row a record: (name, steady tok/s, ms a round, tokens a round, rounds, {kind: (count, mean, median)},
    tok/s at the shared costs or None)."""
    runs = [(path, *rounds_of(path, skip)) for path in paths]
    shared = collections.defaultdict(list)
    for _, _, ms, _ in runs:
        for kind, v in ms.items():
            shared[kind] += v
    cost = {kind: statistics.fmean(v) for kind, v in shared.items()}
    rows = []
    for path, _, ms, tokens in runs:
        n = sum(len(v) for v in ms.values())
        total = sum(sum(v) for v in ms.values())
        tok = sum(tokens.values())
        kinds = {kind: (len(v), statistics.fmean(v), statistics.median(v)) for kind, v in ms.items()}
        priced = sum(len(v) * cost[kind] for kind, v in ms.items())
        rows.append((os.path.basename(path).removesuffix(".json"), 1000.0 * tok / total if total else 0.0,
                     total / n if n else 0.0, tok / n if n else 0.0, n, kinds,
                     1000.0 * tok / priced if len(runs) > 1 and priced else None))
    return rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("records", nargs="+")
    ap.add_argument("--skip", type=int, default=3, help="a reply's first rounds left out (default 3)")
    a = ap.parse_args(argv)
    rows = summarize(a.records, max(0, a.skip))
    kinds = sorted({k for row in rows for k in row[5]}, key=order_of)
    wide = max([len("record")] + [len(row[0]) for row in rows])
    print(f"rounds past each reply's first {max(0, a.skip)}; a kind: its share of the rounds, mean ms / median ms")
    print(f"{'record':{wide}s} {'steady tok/s':>12s} {'shared costs':>12s} {'ms/round':>8s} {'tok/round':>9s} "
          f"{'rounds':>7s} | " + " | ".join(f"{k:>22s}" for k in kinds))
    for name, rate, per_round, tok_round, n, by_kind, priced in rows:
        cells = []
        for k in kinds:
            c = by_kind.get(k)
            cells.append(f"{100.0 * c[0] / n:5.1f}% {c[1]:7.3f} / {c[2]:6.3f}" if c else " " * 22)
        at_shared = f"{priced:12.1f}" if priced is not None else f"{'':12s}"
        print(f"{name:{wide}s} {rate:12.1f} {at_shared} {per_round:8.3f} {tok_round:9.3f} {n:7d} | "
              + " | ".join(cells))
    return 0


if __name__ == "__main__":
    sys.exit(main())
