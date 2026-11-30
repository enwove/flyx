# Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
"""Markdown tables for run_tiers.sh's output directory (run_tiers.sh table CONFIG runs it).

    python3 bench/tiers/tiers_table.py OUT TIER... -- DRAFTER...
    python3 bench/tiers/tiers_table.py --recommended OUT TIER DRAFTER -- DRAFTER...   (run_tiers.sh pack runs it)

OUT/speed/<tier>/<drafter>.<workload>.<rep>.err hold `flyx run`'s reports, <drafter>.vram the sampled memory.used
(MiB); OUT/sizes.tsv the tier files' sizes; OUT/kl/<tier>.txt kld's comparison with the reference; OUT/mismatches.txt
the drafted outputs that are not plain decoding's. Per workload the median over repetitions; a config's headline
tok/s is the geometric mean of its four workloads' medians (tokens/round: the arithmetic mean).

--recommended prints the JSON `flyx pack --recommended` puts in a tier's file: the drafter it runs with when none is
named, and the measurements behind it (every drafter's headline tok/s, KL and top-1 when measured, the commit and GPU).
"""
import json
import math
import os
import re
import statistics
import sys

REPORT = re.compile(r"\[prompt (\d+) \(reused \d+\) \| prefill ([\d.]+) ms \| (\d+) tokens in ([\d.]+) ms = ([\d.]+) "
                    r"tok/s \| (\d+) rounds, ([\d.]+) tokens/round")
WORKLOADS = ("code", "cache", "list", "reason")
KL = re.compile(r"^all\s+(\d+) positions\s+KL mean ([\d.]+)\s+p90 ([\d.]+)\s+p99 ([\d.]+)\s+same top-1\s+([\d.]+)%"
                r"\s+ppl ([\d.]+) \(ref ([\d.]+)\)", re.M)


def report(path):
    try:
        m = REPORT.findall(open(path, errors="replace").read())
    except OSError:
        return None
    if not m:
        return None
    _, _, new, _, tok_s, _, per_round = m[-1]
    if float(tok_s) <= 0:  # no decode timed (a run of one token): a failed workload, not a speed
        return None
    return {"new": int(new), "tok_s": float(tok_s), "per_round": float(per_round)}


def config(out, tier, drafter):
    """Per workload medians and the headline, or None when a workload has no report."""
    d = os.path.join(out, "speed", tier)
    per = {}
    for w in WORKLOADS:
        rs = [r for r in (report(os.path.join(d, f)) for f in sorted(os.listdir(d)) if f.startswith(f"{drafter}.{w}.")
                          and f.endswith(".err")) if r] if os.path.isdir(d) else []
        if not rs:
            return None
        per[w] = (statistics.median(r["tok_s"] for r in rs), statistics.median(r["per_round"] for r in rs))
    head = math.exp(sum(math.log(v[0]) for v in per.values()) / len(per))
    tpr = sum(v[1] for v in per.values()) / len(per)
    return {"per": per, "tok_s": head, "per_round": tpr}


def peak_vram(out, tier, drafter):
    try:
        xs = [int(x) for x in open(os.path.join(out, "speed", tier, f"{drafter}.vram")).read().split() if x.isdigit()]
    except OSError:
        return None
    return max(xs) / 1024 if xs else None


def recommended(out, tier, drafter, drafters):
    mismatched = os.path.exists(os.path.join(out, "mismatches.txt")) and any(
        line.split()[:2] == [tier, drafter] for line in open(os.path.join(out, "mismatches.txt")))
    if mismatched:
        sys.exit(f"{tier} with {drafter}: in mismatches.txt (a drafted text differs from plain decoding's, or was "
                 "not compared)")
    res = {d: config(out, tier, d) for d in drafters}
    if not res.get(drafter):
        sys.exit(f"{tier} with {drafter}: no measurement in {out}/speed")
    head = open(os.path.join(out, "speed-header.txt")).read().splitlines()
    commit = re.search(r"flyx (\S+),", head[0]) if head else None
    gpu = head[1].split(", ")[:2] if len(head) > 1 else []
    measured = {
        "flyx": commit[1] if commit else "unknown",
        "date": head[0][2:12] if head else "unknown",
        "gpu": ", driver ".join(gpu) if gpu else "unknown",
        "workloads": "bench/drafters_27b_common.sh: code, cache, list, reason; decode tok/s, geometric mean",
        "decode_tok_s": {d: round(r["tok_s"], 1) for d, r in res.items() if r},
    }
    try:
        kl = KL.search(open(os.path.join(out, "kl", f"{tier}.txt")).read())
    except OSError:
        kl = None
    if kl:
        measured.update({"kl_vs_reference": float(kl[2]), "top1_vs_reference_pct": float(kl[5]),
                         "kl_positions": int(kl[1])})
        try:  # run_tiers.sh kl's header: the GPU it ran on, often another than the timing one
            kl_head = open(os.path.join(out, "kl", "header.txt")).read().splitlines()
            measured["kl_gpu"] = ", driver ".join(kl_head[1].split(", ")[:2])
        except (OSError, IndexError):
            pass
    print(json.dumps({"drafter": drafter, "measured": measured}, indent=1))


def main(argv):
    if argv[0] == "--recommended":
        sep = argv.index("--")
        return recommended(argv[1], argv[2], argv[3], argv[sep + 1:])
    out = argv[0]
    sep = argv.index("--")
    tiers, drafters = argv[1:sep], argv[sep + 1:]
    sizes = {}
    if os.path.exists(os.path.join(out, "sizes.tsv")):
        for line in open(os.path.join(out, "sizes.tsv")):
            t, s = line.split()
            sizes[t] = int(s) / 1e9
    mismatched = set()
    if os.path.exists(os.path.join(out, "mismatches.txt")):
        for line in open(os.path.join(out, "mismatches.txt")):
            f = line.split()
            mismatched.add((f[0], f[1]))
    drafted = [d for d in drafters if d != "plain"]

    print("| tier | size GB | KL mean | KL p99 | top-1 % | ppl (BF16) | plain tok/s | best drafter | best tok/s | "
          + " | ".join(drafted) + " | peak VRAM GB (best) |")
    print("|" + "---|" * (10 + len(drafted)))
    detail = []
    for t in tiers:
        kl = None
        try:
            kl = KL.search(open(os.path.join(out, "kl", f"{t}.txt")).read())
        except OSError:
            pass
        res = {d: config(out, t, d) for d in drafters}
        ok = {d: r for d, r in res.items() if r and d != "plain" and (t, d) not in mismatched}
        best = max(ok, key=lambda d: ok[d]["tok_s"]) if ok else None
        cell = lambda d: ("fail" if not res[d] else f"{res[d]['tok_s']:.1f} ({res[d]['per_round']:.2f}/r)"  # noqa: E731
                          + (" MISMATCH" if (t, d) in mismatched else ""))
        vram = peak_vram(out, t, best) if best else None
        print(f"| {t} | {sizes.get(t, float('nan')):.2f} | "
              + (f"{float(kl[2]):.4f} | {float(kl[4]):.3f} | {float(kl[5]):.2f} | "
                 f"{float(kl[6]):.3f} ({float(kl[7]):.3f})" if kl else "- | - | - | -")
              + f" | {cell('plain')} | {best or '-'} | {ok[best]['tok_s'] if best else float('nan'):.1f} | "
              + " | ".join(cell(d) for d in drafted) + f" | {vram if vram else float('nan'):.1f} |")
        for d in drafters:
            r = res[d]
            v = peak_vram(out, t, d)
            per = (" | ".join(f"{r['per'][w][0]:.1f} ({r['per'][w][1]:.2f})" for w in WORKLOADS) if r
                   else " | ".join("fail" for _ in WORKLOADS))
            detail.append(f"| {t} | {d} | " + per
                          + f" | {v if v else float('nan'):.1f} |")
    print("\nPer workload: median tok/s (tokens/round) over repetitions; peak VRAM (GB, nvidia-smi memory.used)\n")
    print("| tier | drafter | " + " | ".join(WORKLOADS) + " | peak VRAM GB |")
    print("|" + "---|" * (3 + len(WORKLOADS)))
    print("\n".join(detail))


if __name__ == "__main__":
    main(sys.argv[1:])
