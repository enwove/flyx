# Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
"""Write the GGUF tuning prompts or verify and summarize alternating A/B runs. See gguf_tables.md."""
import argparse
import json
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


def measure(path, reference):
    run = same_runs.read(path)
    failures, _ = same_runs.compare(run, reference)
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
    args = parser.parse_args()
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
