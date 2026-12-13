# Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
"""Exercise real CUDA expert staging and DSpark verification on Inkling-2-Mini NVFP4.

Run on a machine with enough RAM for the model. Adjust --reserve (GB) so the model
has cold groups and the 4096 MiB cap produces both pinned and pageable weights.
The output directory keeps each command, token trace and verbose placement log.
"""

import argparse
import json
from pathlib import Path
import re
import subprocess


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--flyx", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--dspark", required=True)
    parser.add_argument("--reserve", type=float, default=6)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--long", action="store_true", help="also exercise 512 to 65536 rows in one session")
    args = parser.parse_args()
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    base = [args.flyx, "bench", args.model, "--backend", "cuda", "--backend-opt", "moe_situ=exact",
            "--backend-opt", "moe_nvfp4_rounds=q8", "--ignore-eos", "-v"]

    def run(name, flags):
        trace = out / (name + ".json")
        log = out / (name + ".log")
        cmd = base + flags + ["--json", str(trace)]
        with log.open("w", encoding="utf-8") as stream:
            print(json.dumps(cmd), file=stream, flush=True)
            proc = subprocess.run(cmd, stderr=stream)
        if proc.returncode:
            raise RuntimeError(f"{name} exited with {proc.returncode}, see {log}")
        return json.loads(trace.read_text(encoding="utf-8"))["prompts"], log.read_text(encoding="utf-8", errors="replace")

    prompt = out / "short.jsonl"
    prompt.write_text(json.dumps({"question": "Write a Python function that merges two sorted lists, "
                                             "explain the algorithm, and include several tests."}) + "\n", encoding="utf-8")
    short = ["--ctx", "4096", "--load-prefill-rows", "512", "-n", "128", "--prompts", str(prompt),
             "--vram-reserve", str(args.reserve)]
    gpu = ["--backend-opt", "expert_hybrid=0"]
    draft = ["--drafter", "dspark", "--drafter-file", args.dspark, "--width", "3"]
    reference = None
    for cap, modes in [(None, ("gpu", "auto", "dspark")), (4096, ("gpu", "auto", "dspark")), (0, ("auto",))]:
        for mode in modes:
            name = f"{mode}-{cap if cap is not None else 'default'}"
            flags = short + (draft if mode == "dspark" else ["--no-spec"])
            if mode == "gpu":
                flags += gpu
            if cap is not None:
                flags += ["--backend-opt", f"pinned_host_mb={cap}"]
            (row,), log = run(name, flags)
            ids = row["ids"]
            if reference is None:
                reference = ids
            if len(ids) != 128 or ids != reference or (mode == "dspark" and not row["drafted"]):
                raise RuntimeError(f"{name} failed token parity or skipped verification")
            tiers = re.findall(r"pinned_weights=([\d.]+) MiB pageable_weights=([\d.]+) MiB", log)
            if not tiers:
                raise RuntimeError(f"{name} did not report weight placement")
            for pin, spill in tiers:
                if cap is not None and (float(pin) > cap or not float(spill) or (cap and not float(pin))):
                    raise RuntimeError(f"{name} missed the requested placement, check --reserve and {name}.log")
            jobs = sum(map(int, re.findall(r"handed the CPU (\d+) times", log)))
            if mode == "gpu" or cap == 0:
                if jobs or re.search(r"\b[1-9]\d* CPU candidate groups", log):
                    raise RuntimeError(f"{name} unexpectedly selected CPU work")
            elif not jobs:
                raise RuntimeError(f"{name} did not exercise CPU handoff, check --reserve and hardware rates")
            print(f"{name} matched all 128 tokens, {jobs} CPU handoffs", flush=True)

    if args.long:
        lengths = [n for n in (512, 8192, 32768, 65536) for _ in range(3)]
        path = out / "lengths.jsonl"
        with path.open("w", encoding="utf-8") as stream:
            for i, n in enumerate(lengths):
                j = i % 3
                ids = [1000 + j + n // 8] + [1000 + (k * 43 + j) % 3000 for k in range(n - 1)]
                print(json.dumps({"ids": ids, "prefix_reuse": False}), file=stream)
        rows, _ = run("lengths", ["--ctx", "67584", "--no-spec", "-n", "8", "--prompts", str(path), "--reuse-session"])
        if [r["prompt_tokens"] for r in rows] != lengths or any(r["prefix_reuse"] or len(r["ids"]) != 8 for r in rows):
            raise RuntimeError("incomplete long-context sweep")
        print("All 12 prefill requests finished")


if __name__ == "__main__":
    main()
