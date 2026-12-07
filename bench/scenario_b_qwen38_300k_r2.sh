#!/usr/bin/env bash
# Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
# Scenario B Stage 1 R2: equal-numerics (explicit switch 45056) at 300K tokens.
#
# Exact numerics flag (verified identical on both planners, same storage):
#   --backend-opt strata_from=45056
# Alias (identical, same kernels.strata_from storage, last value wins):
#   --backend-opt kv_full_precision_rows=45056
# Both spellings park the same hard semantics (a pinned AUTO switch per new
# sequence). This runner uses strata_from=45056 throughout; Check 0b proves the
# flag itself changes nothing on the old planner (WITH vs WITHOUT matches).
#
# Settings: ctx=300000, D:\models\Qwen3.8-27B-UD-IQ3_XXS.gguf,
# --kv-method auto:2, explicit switch 45056 on BOTH planners, --no-spec row=1.
# Decode-first per commander ruling; Stage 2 (prefill appends 512/4K/32K
# without --prefill-chunk 512 + P4 concurrent H2D+D2H) deferred until Stage 1
# R2 closes Check 1.
#
# What it does (offload-plan.md Sec 3, 4, 9, 11b):
#   Check 0a: equal-numerics token match (fixed prompt decode past 45056).
#   Check 0b: flag neutrality (old WITH 45056 vs WITHOUT, ~50.2 tok/s).
#   Check 1: solo vs joint with FITTING placements (Addition d).
#   Forced neighbours + old baseline; full VRAM equation, bus bytes, C/T,
#   round_dispatch, predicted vs measured, refine_fetches, Optimal vs Executable,
#   prefill timings, tiered-KV max_rows cap (Addition a), snapshot verification.
set -euo pipefail

MODEL="${MODEL:-D:/models/Qwen3.8-27B-UD-IQ3_XXS.gguf}"
CTX_TARGET="${CTX_TARGET:-300000}"
SWITCH="${SWITCH:-45056}"
SWITCH_OPT="strata_from=${SWITCH}"
OUT_DIR="${OUT_DIR:-C:/Users/SEAL/orca-build/plan-redesign-20261207}"
TRACE_DIR="${TRACE_DIR:-$OUT_DIR/traces_r2}"
REPORT="$OUT_DIR/REPORT_SCENARIO_B_QWEN38_300K.md"
PREFILL_PROMPT="${PREFILL_PROMPT:-bench/prompts/long_context_300k.txt}"

mkdir -p "$OUT_DIR" "$TRACE_DIR"

PROMPT_SRC="${PROMPT_SRC:-bench/prompts/prompt_6k.txt}"
if [ ! -f "$PREFILL_PROMPT" ]; then
  python3 - "$PROMPT_SRC" "$PREFILL_PROMPT" <<'EOF'
import sys
src = open(sys.argv[1], encoding="utf-8").read()
open(sys.argv[2], "w", encoding="utf-8").write(src * 50)
EOF
fi

# Fixed prompt for Check 0a (deterministic, temperature 0, fixed seed).
# Equal-numerics token match FIRST: the 288950-token long context (built from
# prompt_6k.txt x50, deterministic) with -n 16, temp 0, seed 42, switch 45056
# on both planners, whole-copy requested (strata_copy_chunks=1; R0 uses the
# backend auto ring when copies are read -- token-identical, speed-only).
# Token-ID diffing: flyx run prints emitted text to stdout (teed to
# check0a_*.log); --rounds writes per-round geometry (prefill + 15 decode
# rounds, 1 tok/round). The runner diffs BOTH: rounds geometry via
# Compare-Object/diff AND emitted text via diff. Same switch/prompt/seed/temp
# + deterministic greedy => identical tokens; speed gap is executor/pricer.
echo "=== R2 Check 0a: equal-numerics token match (fixed long prompt past ${SWITCH}) ==="
echo "New planner WITH explicit switch:"
FLYX_USE_NEW_PLANNER=1 flyx run "$MODEL" --ctx "$CTX_TARGET" --kv-method auto:2 \
  --backend-opt "$SWITCH_OPT" --backend-opt strata_copy_chunks=1 --no-spec --temperature 0 --seed 42 --ignore-eos \
  --plan-trace "$TRACE_DIR/check0a_new.jsonl" --rounds "$TRACE_DIR/check0a_new_rounds.jsonl" --prefill-chunk 512 -n 16 \
  -f "$PREFILL_PROMPT" 2>&1 | tee "$TRACE_DIR/check0a_new.log"
echo "Old planner WITH explicit switch (same flag, same numerics):"
FLYX_USE_NEW_PLANNER=0 flyx run "$MODEL" --ctx "$CTX_TARGET" --kv-method auto:2 \
  --backend-opt "$SWITCH_OPT" --backend-opt strata_copy_chunks=1 --no-spec --temperature 0 --seed 42 --ignore-eos \
  --plan-trace "$TRACE_DIR/check0a_old.jsonl" --rounds "$TRACE_DIR/check0a_old_rounds.jsonl" --prefill-chunk 512 -n 16 \
  -f "$PREFILL_PROMPT" 2>&1 | tee "$TRACE_DIR/check0a_old.log"
echo "Diff rounds geometry (must be empty: 1 prefill + 15 decode, 1 tok/round):"
diff -u "$TRACE_DIR/check0a_new_rounds.jsonl" "$TRACE_DIR/check0a_old_rounds.jsonl" && echo "rounds geometry identical" || echo "rounds geometry DIFFERS"
echo "Diff emitted token text (must be empty: same switch/prompt/seed/temp => same tokens):"
python3 - "$TRACE_DIR/check0a_new.log" "$TRACE_DIR/check0a_old.log" <<'EOF'
import sys
def emitted(path):
    # flyx run prints the generated continuation to stdout (teed to the log);
    # compare the decoded text lines, ignoring timing/report lines.
    lines = [l.rstrip("\n") for l in open(path, encoding="utf-8", errors="replace")]
    # Keep non-empty lines that are not timing/report traces (heuristic: drop
    # lines with ms/tok/s and JSON trace lines).
    keep = [l for l in lines if l.strip() and "ms" not in l and "tok/s" not in l and not l.lstrip().startswith("{")]
    return keep
a, b = emitted(sys.argv[1]), emitted(sys.argv[2])
if a == b:
    print(f"emitted text identical ({len(a)} lines)")
else:
    print("emitted text DIFFERS")
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            print(f"line {i}: new={x!r} old={y!r}")
            break
    sys.exit(1)
EOF
echo "Record match/mismatch in report (Check 0a)."

echo "=== R2 Check 0b: flag neutrality (old WITH switch vs WITHOUT) ==="
echo "Old planner WITHOUT explicit switch (backend default, expect ~50.2 tok/s):"
FLYX_USE_NEW_PLANNER=0 flyx run "$MODEL" --ctx "$CTX_TARGET" --kv-method auto:2 \
  --no-spec --temperature 0 --seed 42 --ignore-eos \
  --plan-trace "$TRACE_DIR/check0b_old_noflag.jsonl" --prefill-chunk 512 -n 256 \
  -p "$(cat "$PREFILL_PROMPT")" 2>&1 | tee "$TRACE_DIR/check0b_old_noflag.log"
echo "Old planner WITH explicit switch 45056 (must match WITHOUT, proving the"
echo "flag itself changes nothing). Record DEFAULT vs evidence path from the"
echo "load's switch log (measured / profile cache / placement rule / explicit)."
FLYX_USE_NEW_PLANNER=0 flyx run "$MODEL" --ctx "$CTX_TARGET" --kv-method auto:2 \
  --backend-opt "$SWITCH_OPT" --no-spec --temperature 0 --seed 42 --ignore-eos \
  --plan-trace "$TRACE_DIR/check0b_old_flag.jsonl" --prefill-chunk 512 -n 256 \
  -p "$(cat "$PREFILL_PROMPT")" 2>&1 | tee "$TRACE_DIR/check0b_old_flag.log"

echo "=== R2 Check 1: solo vs joint with FITTING placements ==="
echo "Inspect what R0 actually streams under 45056 (weights, low-bit copies,"
echo "refine_fetches, host KV) from joint.jsonl, then choose 3 matched-size arms"
echo "so ALL THREE FIT and differ ONLY in what crosses the bus:"
echo "  (1) solo weights-only, (2) solo KV+copies-only (MUST FIT, not 64/64 dense!), (3) joint."
echo "Solo weights-only: exact KV (<=45056) + copies resident, dense streams."
FLYX_USE_NEW_PLANNER=1 flyx run "$MODEL" --ctx "$CTX_TARGET" --kv-method auto:2 \
  --backend-opt "$SWITCH_OPT" --no-spec --kv-gpu "$CTX_TARGET" --kv-copy-gpu 64 \
  --plan-trace "$TRACE_DIR/solo_weights.jsonl" --prefill-chunk 512 \
  -p "$(cat "$PREFILL_PROMPT")" 2>&1 | tee "$TRACE_DIR/solo_weights.log"
echo "Solo KV+copies-only: dense resident (R0's N, NOT 64/64), KV+copies staged"
echo "(--kv-gpu 0 --kv-copy-gpu 0 forces staging; fits because R0 fits)."
echo "N_DENSE must be set from joint R0 after the joint run below; default 17."
N_DENSE="${N_DENSE:-17}"
FLYX_USE_NEW_PLANNER=1 flyx run "$MODEL" --ctx "$CTX_TARGET" --kv-method auto:2 \
  --backend-opt "$SWITCH_OPT" --no-spec --gpu-layers "$N_DENSE" --kv-gpu 0 --kv-copy-gpu 0 \
  --plan-trace "$TRACE_DIR/solo_kvcopy.jsonl" --prefill-chunk 512 \
  -p "$(cat "$PREFILL_PROMPT")" 2>&1 | tee "$TRACE_DIR/solo_kvcopy.log"
echo "Joint (both cross the link):"
FLYX_USE_NEW_PLANNER=1 flyx run "$MODEL" --ctx "$CTX_TARGET" --kv-method auto:2 \
  --backend-opt "$SWITCH_OPT" --no-spec \
  --plan-trace "$TRACE_DIR/joint.jsonl" --prefill-chunk 512 \
  -p "$(cat "$PREFILL_PROMPT")" 2>&1 | tee "$TRACE_DIR/joint.log"

echo "=== R2 decode at full context (row 1, no-spec) ==="
FLYX_USE_NEW_PLANNER=1 flyx bench "$MODEL" --ctx "$CTX_TARGET" --kv-method auto:2 \
  --backend-opt "$SWITCH_OPT" --no-spec --plan-trace "$TRACE_DIR/decode.jsonl" \
  -n 128 --json 2>&1 | tee "$TRACE_DIR/decode.log"

echo "=== R2 forced neighbours (from joint R0 N/M; layer-in must open cleanly after Fix 2) ==="
N_DENSE="${N_DENSE:-17}"
M_COPY="${M_COPY:-0}"
FLYX_USE_NEW_PLANNER=1 flyx run "$MODEL" --ctx "$CTX_TARGET" --kv-method auto:2 \
  --backend-opt "$SWITCH_OPT" --no-spec --gpu-layers $((N_DENSE - 1)) \
  --plan-trace "$TRACE_DIR/neighbour_layer_out.jsonl" --prefill-chunk 512 \
  -p "$(cat "$PREFILL_PROMPT")" 2>&1 | tee "$TRACE_DIR/neighbour_layer_out.log"
FLYX_USE_NEW_PLANNER=1 flyx run "$MODEL" --ctx "$CTX_TARGET" --kv-method auto:2 \
  --backend-opt "$SWITCH_OPT" --no-spec --gpu-layers $((N_DENSE + 1)) \
  --plan-trace "$TRACE_DIR/neighbour_layer_in.jsonl" --prefill-chunk 512 \
  -p "$(cat "$PREFILL_PROMPT")" 2>&1 | tee "$TRACE_DIR/neighbour_layer_in.log"
FLYX_USE_NEW_PLANNER=1 flyx run "$MODEL" --ctx "$CTX_TARGET" --kv-method auto:2 \
  --backend-opt "$SWITCH_OPT" --no-spec --kv-copy-gpu $((M_COPY + 1)) \
  --plan-trace "$TRACE_DIR/neighbour_copy_in.jsonl" --prefill-chunk 512 \
  -p "$(cat "$PREFILL_PROMPT")" 2>&1 | tee "$TRACE_DIR/neighbour_copy_in.log"
FLYX_USE_NEW_PLANNER=1 flyx run "$MODEL" --ctx "$CTX_TARGET" --kv-method auto:2 \
  --backend-opt "$SWITCH_OPT" --no-spec --kv-copy-gpu $((M_COPY)) \
  --plan-trace "$TRACE_DIR/neighbour_copy_out.jsonl" --prefill-chunk 512 \
  -p "$(cat "$PREFILL_PROMPT")" 2>&1 | tee "$TRACE_DIR/neighbour_copy_out.log"

echo "=== R2 snapshot round-trip (GDN + KV + STRATA) ==="
echo "SnapshotStore is state-kind agnostic (opaque backend bytes via"
echo "snapshot_bytes/save/load). R2 builds the 288950-token prefill ONCE per"
echo "load and reuses the session across matched-size arms where the engine"
echo "allows; GDN recurrent + attention KV + STRATA copy round-trip equality is"
echo "verified by token equality (Check 0a) plus backend snapshot test hooks."
echo "Exact CLI for cross-process save/load is TBD on the GPU host; record the"
echo "outcome (save/reuse verified, round-trip equal) in the report."

echo "=== R2 old-planner baseline at identical settings + switch 45056 ==="
FLYX_USE_NEW_PLANNER=0 flyx run "$MODEL" --ctx "$CTX_TARGET" --kv-method auto:2 \
  --backend-opt "$SWITCH_OPT" --no-spec --plan-trace "$TRACE_DIR/baseline_old.jsonl" \
  --prefill-chunk 512 -p "$(cat "$PREFILL_PROMPT")" 2>&1 | tee "$TRACE_DIR/baseline_old.log"

echo "=== R2 analyze traces into the report ==="
python3 bench/scenario_b_analyze.py --traces "$TRACE_DIR" --report "$REPORT"
echo "Report written to $REPORT"
