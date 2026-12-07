#!/usr/bin/env bash
# Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
# Scenario B runner: bus contention on Qwen3.8-27B at ~300K tokens (RTX 5070 Ti 16 GB).
#
# STATUS: NOT YET RUN. GPU execution is forbidden in Phase 2 (item 391,
# ctx_224db86537ab owns the GPU for the 3 plan fixes). Run this only on the GPU
# host after `git rebase` onto that item's head, with gpu.lock free.
#
# What it does (offload-plan.md Sections 3, 5e, 7, 9), DECODE-FIRST per commander
# ruling msg_f975993e5ff4:
#   STAGE 1 (do first, report first):
#   (a) determines the max admitted context up to 300K and logs the limiter +
#       KV method + switch point (kv_full_precision_rows / strata_from);
#   (b) builds the long context ONCE per load and reuses the session across all
#       units (KV snapshot save/load across units is the engine's own
#       SnapshotStore machinery, core/session/store.cpp: opaque backend bytes
#       via snapshot_bytes/save/load, state-kind agnostic at the store layer;
#       GDN recurrent + attention KV + STRATA copy coverage must be confirmed on
#       the GPU run by a snapshot round-trip token check, see step 5);
#   (c) runs the solo-vs-joint check first, then decode (row 1 + captured draft
#       widths at full context), forced neighbours (one more layer out + one
#       more copy in, the reverse), and the old-planner baseline at identical
#       settings;
#   (d) writes REPORT_SCENARIO_B_QWEN38_300K.md via scenario_b_analyze.py.
#   STAGE 2 (DEFERRED until Stage 1 decode is run & reported):
#   prefill appends (512, 4K, 32K near full context) and P4 concurrent H2D+D2H
#   upload-against-download measurement & pricing (kept below but clearly
#   marked; do not run until Stage 1 is green).
#
# Forced neighbours map to load knobs (R0 variants under the new planner):
#   one more layer out ........ --gpu-layers N-1
#   one more layer back ........ --gpu-layers N+1
#   one more copy in ........... --kv-copy-gpu M+1
#   one more copy out .......... --kv-copy-gpu M-1
#   solo weights-only .......... --kv-gpu CTX --kv-copy-gpu ALL (copies+KV resident)
#   solo kv-copy-only .......... --gpu-layers ALL (dense resident)
#   old planner baseline ....... FLYX_USE_NEW_PLANNER=0 (default) at same settings
set -euo pipefail

MODEL="${MODEL:-unsloth/Qwen3.8-27B-GGUF:UD-IQ3_XXS}"
CTX_TARGET="${CTX_TARGET:-300000}"
OUT_DIR="${OUT_DIR:-C:/Users/SEAL/orca-build/plan-redesign-20261207}"
TRACE_DIR="${TRACE_DIR:-$OUT_DIR/traces}"
REPORT="$OUT_DIR/REPORT_SCENARIO_B_QWEN38_300K.md"
PREFILL_PROMPT="${PREFILL_PROMPT:-bench/prompts/long_context_300k.txt}"

mkdir -p "$OUT_DIR" "$TRACE_DIR"

# Long-context prompt: repeat an existing prompt file to ~300K tokens once per
# load (the engine builds the context once and reuses the session; snapshot
# save/load across units is internal SnapshotStore machinery, see header).
PROMPT_SRC="${PROMPT_SRC:-bench/prompts/prompt_6k.txt}"
if [ ! -f "$PREFILL_PROMPT" ]; then
  python3 - "$PROMPT_SRC" "$PREFILL_PROMPT" <<'EOF'
import sys
src = open(sys.argv[1], encoding="utf-8").read()
# ~6K tokens per copy: 50 copies land near 300K tokens.
open(sys.argv[2], "w", encoding="utf-8").write(src * 50)
EOF
fi

echo "=== Scenario B step 0: max admitted context (limiter + KV method + switch) ==="
# --ctx max fails fast naming the missing memory and the maximum supported
# context; the load log names trained_ctx vs VRAM vs host-RAM limiter,
# the KV method, and the strata switch (kv_full_precision_rows / strata_from).
FLYX_USE_NEW_PLANNER=1 flyx run "$MODEL" --ctx max --kv-method auto:2 \
  --plan-trace "$TRACE_DIR/max_ctx.jsonl" -p "hello" 2>&1 | tee "$TRACE_DIR/max_ctx.log"

echo "=== Scenario B step 1: solo-vs-joint first (weights only, KV+copies only, both) ==="
# Solo weights-only: exact KV + copies resident, dense streams.
FLYX_USE_NEW_PLANNER=1 flyx run "$MODEL" --ctx "$CTX_TARGET" --kv-method auto:2 \
  --kv-gpu "$CTX_TARGET" --kv-copy-gpu 64 \
  --plan-trace "$TRACE_DIR/solo_weights.jsonl" --prefill-chunk 512 \
  -p "$(cat "$PREFILL_PROMPT")" 2>&1 | tee "$TRACE_DIR/solo_weights.log"
# Solo KV+copy-only: dense resident, KV + copies stage.
FLYX_USE_NEW_PLANNER=1 flyx run "$MODEL" --ctx "$CTX_TARGET" --kv-method auto:2 \
  --gpu-layers 64 \
  --plan-trace "$TRACE_DIR/solo_kvcopy.jsonl" --prefill-chunk 512 \
  -p "$(cat "$PREFILL_PROMPT")" 2>&1 | tee "$TRACE_DIR/solo_kvcopy.log"
# Joint: both cross the link. The joint finish must match the shared-queue
# price; if the pricer priced classes separately, fix that defect first.
FLYX_USE_NEW_PLANNER=1 flyx run "$MODEL" --ctx "$CTX_TARGET" --kv-method auto:2 \
  --plan-trace "$TRACE_DIR/joint.jsonl" --prefill-chunk 512 \
  -p "$(cat "$PREFILL_PROMPT")" 2>&1 | tee "$TRACE_DIR/joint.log"

echo "=== Scenario B step 2: decode at full context (row 1 + captured draft widths) ==="
FLYX_USE_NEW_PLANNER=1 flyx bench "$MODEL" --ctx "$CTX_TARGET" --kv-method auto:2 \
  --drafter dflash2 --plan-trace "$TRACE_DIR/decode.jsonl" -n 128 --json 2>&1 | \
  tee "$TRACE_DIR/decode.log"

echo "=== Scenario B STAGE 2 (DEFERRED until Stage 1 decode is run & reported): ==="
echo "=== prefill appends near full context (512 / 4K / 32K) ==="
echo "=== (plus P4 concurrent H2D+D2H upload-against-download measurement) ==="
for ROWS in 512 4096 32768; do
  FLYX_USE_NEW_PLANNER=1 flyx run "$MODEL" --ctx "$CTX_TARGET" --kv-method auto:2 \
    --plan-trace "$TRACE_DIR/append_${ROWS}.jsonl" --prefill-chunk "$ROWS" \
    -p "$(cat "$PREFILL_PROMPT")" 2>&1 | tee "$TRACE_DIR/append_${ROWS}.log"
done

echo "=== Scenario B step 4: forced neighbours (one layer out/in, one copy in/out) ==="
# Baselines N/M are read from the joint load's R0 (resident dense layers and
# device copy count in joint.jsonl); edit these after step 1 if they moved.
N_DENSE="${N_DENSE:-60}"
M_COPY="${M_COPY:-0}"
FLYX_USE_NEW_PLANNER=1 flyx run "$MODEL" --ctx "$CTX_TARGET" --kv-method auto:2 \
  --gpu-layers $((N_DENSE - 1)) --plan-trace "$TRACE_DIR/neighbour_layer_out.jsonl" \
  --prefill-chunk 512 -p "$(cat "$PREFILL_PROMPT")" 2>&1 | tee "$TRACE_DIR/neighbour_layer_out.log"
FLYX_USE_NEW_PLANNER=1 flyx run "$MODEL" --ctx "$CTX_TARGET" --kv-method auto:2 \
  --gpu-layers $((N_DENSE + 1)) --plan-trace "$TRACE_DIR/neighbour_layer_in.jsonl" \
  --prefill-chunk 512 -p "$(cat "$PREFILL_PROMPT")" 2>&1 | tee "$TRACE_DIR/neighbour_layer_in.log"
FLYX_USE_NEW_PLANNER=1 flyx run "$MODEL" --ctx "$CTX_TARGET" --kv-method auto:2 \
  --kv-copy-gpu $((M_COPY + 1)) --plan-trace "$TRACE_DIR/neighbour_copy_in.jsonl" \
  --prefill-chunk 512 -p "$(cat "$PREFILL_PROMPT")" 2>&1 | tee "$TRACE_DIR/neighbour_copy_in.log"
FLYX_USE_NEW_PLANNER=1 flyx run "$MODEL" --ctx "$CTX_TARGET" --kv-method auto:2 \
  --kv-copy-gpu $((M_COPY)) --plan-trace "$TRACE_DIR/neighbour_copy_out.jsonl" \
  --prefill-chunk 512 -p "$(cat "$PREFILL_PROMPT")" 2>&1 | tee "$TRACE_DIR/neighbour_copy_out.log"

echo "=== Scenario B step 5: snapshot round-trip token check (GDN + KV + STRATA) ==="
# The store layer is state-kind agnostic (opaque backend bytes); the backend's
# snapshot must round-trip GDN recurrent state, attention KV, and STRATA copy
# pools bit-for-bit. Re-decode after a snapshot save/load cycle and require
# identical tokens. (Exact CLI TBD on the GPU host from the backend's snapshot
# test hooks; record the outcome in the report.)

echo "=== Scenario B step 6: old-planner baseline at identical settings ==="
FLYX_USE_NEW_PLANNER=0 flyx run "$MODEL" --ctx "$CTX_TARGET" --kv-method auto:2 \
  --plan-trace "$TRACE_DIR/baseline_old.jsonl" --prefill-chunk 512 \
  -p "$(cat "$PREFILL_PROMPT")" 2>&1 | tee "$TRACE_DIR/baseline_old.log"

echo "=== Scenario B step 7: analyze traces into the report ==="
python3 bench/scenario_b_analyze.py --traces "$TRACE_DIR" --report "$REPORT"
echo "Report written to $REPORT"
