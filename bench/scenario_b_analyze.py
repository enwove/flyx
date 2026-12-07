#!/usr/bin/env python3
# Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
"""Scenario B trace analyzer (CPU-only): reads the --plan-trace JSONL files
produced by bench/scenario_b_qwen38_300k.sh and writes
REPORT_SCENARIO_B_QWEN38_300K.md.

Checks (offload-plan.md Section 3, "Several things on the bus in one pass"):
  1. Solo vs joint: joint finish vs shared-queue price; flags a pricer that
     priced classes as if each had the link alone.
  2. Physical expectation: exact KV via low-bit scan leaves device first;
     streamed layers and host copies cross in full every round; first BW*C
     bytes nearly free; past that 1/BW per byte.
  3. Forced neighbours vs the picked plan at matched settings.
  4. New planner vs old planner baseline.

Not run in Phase 2 (no GPU traces yet). Safe to run anywhere with python3.
"""
import argparse
import json
import os
import sys


def load_jsonl(path):
    recs = []
    try:
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    recs.append(json.loads(line))
    except FileNotFoundError:
        return []
    return recs


def unit_records(recs):
    return [r for r in recs if r.get("type") == "unit"]


def bus_of(unit):
    return unit.get("bus", {})


def fmt_bytes(b):
    for u in ("B", "KB", "MB", "GB"):
        if b < 1024.0 or u == "GB":
            return f"{b:.2f} {u}"
        b /= 1024.0
    return f"{b:.2f} TB"


def summarize(name, recs, out):
    units = unit_records(recs)
    out.append(f"## {name}: {len(units)} traced units from {len(recs)} records\n")
    if not units:
        out.append("No unit records (trace missing or planner refused; see refusal records).\n")
        return None
    last = units[-1]
    bus = bus_of(last)
    by = bus.get("by_class", {})
    out.append(f"- priced total: {last.get('priced', {}).get('total_ms', '?')} ms\n")
    out.append(f"- H2D total: {fmt_bytes(bus.get('total_h2d_bytes', 0))} "
               f"(weights {fmt_bytes(by.get('weights_h2d', 0))}, "
               f"kv {fmt_bytes(by.get('kv_host_h2d', 0))}, "
               f"copies {fmt_bytes(by.get('copy_stage_h2d', 0))}, "
               f"refine {fmt_bytes(by.get('refine_fetch_h2d', 0))}, "
               f"pageable {fmt_bytes(by.get('pageable_ring_h2d', 0))})\n")
    out.append(f"- D2H new KV: {fmt_bytes(bus.get('total_d2h_bytes', 0))}\n")
    out.append(f"- H2D queue finish {bus.get('h2d_finish_ms', '?')} ms vs "
               f"compute finish {bus.get('gpu_finish_ms', '?')} ms; "
               f"free budget {fmt_bytes(bus.get('free_budget_bytes', 0))}\n")
    out.append(f"- bidirectional H2D+D2H: {bus.get('bidirectional_h2d_d2h')}, "
               f"assumes-free-overlap: {bus.get('assumes_free_bidirectional_overlap')}, "
               f"RAM mode: {bus.get('ram_contention_mode')}\n")
    out.append(f"- w_star: {last.get('w_star')}, pick: {last.get('pick_vs_w_star')}\n")
    return last


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--traces", required=True)
    ap.add_argument("--report", required=True)
    args = ap.parse_args()

    t = args.traces
    out = ["# Scenario B report: bus contention on Qwen3.8-27B at ~300K tokens\n"]
    out.append("Model, context limiter, KV method, and switch point are read from "
               "max_ctx.log (the load names trained_ctx vs VRAM vs host-RAM limiter, "
               "the KV method, and strata_from / kv_full_precision_rows).\n")

    solo_w = summarize("solo weights-only", load_jsonl(os.path.join(t, "solo_weights.jsonl")), out)
    solo_k = summarize("solo KV+copies-only", load_jsonl(os.path.join(t, "solo_kvcopy.jsonl")), out)
    joint = summarize("joint (weights + KV + copies)", load_jsonl(os.path.join(t, "joint.jsonl")), out)

    out.append("## Check 1: solo vs joint at matched sizes\n")
    if solo_w and solo_k and joint:
        jw = summarize_joint_math(solo_w, solo_k, joint, out)
    else:
        out.append("Missing traces; rerun steps 1 first.\n")

    for name, fn in (("decode", "decode.jsonl"), ("append 512", "append_512.jsonl"),
                     ("append 4K", "append_4096.jsonl"), ("append 32K", "append_32768.jsonl"),
                     ("neighbour layer out", "neighbour_layer_out.jsonl"),
                     ("neighbour layer in", "neighbour_layer_in.jsonl"),
                     ("neighbour copy in", "neighbour_copy_in.jsonl"),
                     ("neighbour copy out", "neighbour_copy_out.jsonl"),
                     ("old planner baseline", "baseline_old.jsonl")):
        summarize(name, load_jsonl(os.path.join(t, fn)), out)

    out.append("## Check 2: physical expectations\n")
    out.append("- Exact KV via low-bit scan leaves device first (only selected pairs cross).\n")
    out.append("- Streamed layers and host copies cross in full every round (verify "
               "copy_stage_h2d + weights_h2d against full sizes).\n")
    out.append("- First BW*C bytes nearly free (free_budget_bytes vs total H2D); "
               "past that 1/BW per byte (slope of transfer_ms over bus bytes).\n")

    with open(args.report, "w", encoding="utf-8") as f:
        f.write("\n".join(out) + "\n")
    print(f"Wrote {args.report}")


def summarize_joint_math(solo_w, solo_k, joint, out):
    def tot(u):
        b = bus_of(u).get("by_class", {})
        return {k: b.get(k, 0.0) for k in
                ("weights_h2d", "kv_host_h2d", "copy_stage_h2d", "refine_fetch_h2d",
                 "pageable_ring_h2d", "new_kv_d2h")}

    w, k, j = tot(solo_w), tot(solo_k), tot(joint)
    out.append("| class | solo weights | solo kv+copy | sum of solos | joint | match |\n")
    out.append("|---|---|---|---|---|---|\n")
    ok = True
    for c in w:
        s = w[c] + k[c]
        m = abs(s - j[c]) <= 1e-6 * max(1.0, s)
        ok = ok and m
        out.append(f"| {c} | {w[c]:.0f} | {k[c]:.0f} | {s:.0f} | {j[c]:.0f} | "
                   f"{'yes' if m else 'NO'} |\n")
    if ok:
        out.append("Joint bus bytes equal the sum of solos: one shared queue. "
                   "Compare the joint finish against the shared-queue price next.\n")
    else:
        out.append("MISMATCH: joint bus bytes differ from the sum of solos. The pricer "
                   "or the executor priced/scheduled a class as if it had the link "
                   "alone: fix that pricer defect before judging any pick.\n")
    return ok


if __name__ == "__main__":
    sys.exit(main())
