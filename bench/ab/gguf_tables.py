# Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
"""Write prompts, select repeatable one-row rules and verify alternating A/B runs. See gguf_tables.md."""
import argparse
import json
import re
import tomllib
from pathlib import Path
from statistics import median

import same_runs

QUESTIONS = (
    "Describe how a B-tree handles insertions.",
    "Write Python code that merges two sorted lists.",
    "The square of 17 is",
    "What is the role of ATP in a cell?",
    "Explain a hash collision with an example.",
    "Translate this into French: A tree grows by the river.",
)
LENGTHS = (256, 1024, 2048)


def prompts():
    for question in QUESTIONS:
        yield {"question": question}
    for length in LENGTHS:
        yield {"ids": [1 + (17 * i) % 30000 for i in range(length)]}


# cuda_bench prints the rule for each exact width immediately after the timing comment.
ROUND = re.compile(r"# round shape (\w+) N=(\d+) rows=1 active=(-?\d+) ([\d.]+) us "
                   r"best=(-?\d+) ([\d.]+) us; K:count (.+)")


def read_rounds(path):
    text = path.read_text(encoding="utf-8")
    table = tomllib.loads(text)
    shapes = {}
    lines = iter(text.splitlines())
    for line in lines:
        m = ROUND.fullmatch(line)
        if not m:
            continue
        dtype, width, active, baseline, best, measured, counts = m.groups()
        n = int(width)
        rule = next(lines, "").removeprefix("# ")
        parsed = tomllib.loads("rule = [" + rule + "]")["rule"]
        key = (dtype, n)
        if (key in shapes or len(parsed) != 1 or parsed[0].get("types") != [dtype]
                or parsed[0].get("rows") != [1, 1] or parsed[0].get("n_min", 0) != n - 1
                or parsed[0].get("n_max") != n or not 0 < float(measured) <= float(baseline)):
            raise ValueError(f"{path}: invalid or duplicate one-row measurement for {dtype} N={n}")
        saved = float(baseline) - float(measured)
        winner = (best, rule) if saved >= 1 and saved / float(baseline) >= 0.005 else None
        shapes[key] = (counts, active, winner)
    if not shapes:
        raise ValueError(f"{path}: no single-row timings")
    return (table["sku"], table["devices"]), shapes


def select_rounds(first, second):
    device, a = read_rounds(first)
    other, b = read_rounds(second)
    if device != other or a.keys() != b.keys() or any(a[k][:2] != b[k][:2] for k in a):
        raise ValueError("expected the same GPU, matrix shapes, counts and baseline configurations")
    return [winner[1] for key, (_, _, winner) in a.items() if winner and winner == b[key][2]]


def measure(path, reference):
    run = same_runs.read(path)
    failures, _ = same_runs.compare(run, reference)
    if not run.get("device") or run["device"] != reference["device"]:
        failures.append("GPU differs from reference")
    rows = run["prompts"]
    if len(rows) != len(QUESTIONS) + len(LENGTHS) or any(len(p["ids"]) != 128 for p in rows):
        failures.append("expected 128 tokens on every prompt")
    if [(p["i"], p["trace"]) for p in rows] != [(p["i"], p["trace"]) for p in reference["prompts"]]:
        failures.append("prompt order or full round trace differs")
    if failures:
        raise SystemExit(f"{path}: {failures[0]}")
    # The first question warms up each fresh process. Its output is still checked above.
    times = {k: sum(p[k + "_ms"] for p in rows[1:]) for k in ("decode", "prefill", "plan")}
    times["total"] = sum(times.values())
    return times


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--prompts", type=Path, metavar="FILE")
    action.add_argument("--compare", type=Path, metavar="DIR")
    action.add_argument("--select-rounds", nargs=2, type=Path, metavar=("FIRST", "SECOND"),
                        help="print single-row rules that win both cuda_bench tune blocks_round runs")
    args = parser.parse_args()
    if args.select_rounds:
        for rule in select_rounds(*args.select_rounds):
            print(rule)
        return
    if args.prompts:
        args.prompts.write_bytes("".join(json.dumps(p) + "\n" for p in prompts()).encode())
        return
    reference = same_runs.read(args.compare / "ref.json")
    pairs = [[measure(args.compare / f"{tag}{i}.json", reference) for tag in "AB"] for i in range(6)]
    for key in pairs[0][0]:
        changes = [100 * (a[key] / b[key] - 1) for a, b in pairs]
        print(f"{key:8}  A/B ms", " ".join(f"{a[key]:.3f}/{b[key]:.3f}" for a, b in pairs),
              f"median speedup {median(changes):+.3f}%  wins {sum(c > 0 for c in changes)}/{len(pairs)}")


if __name__ == "__main__":
    main()
