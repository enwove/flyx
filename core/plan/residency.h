// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Per-layer residency seam (offload-plan.md Sections 7, 9, 13): LayerResidency, choose_residency, resplit.
// Pure: plain data in/out, zero backend calls, zero clocks. One implementation, dedicated unit tests.
#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "core/plan/baked_state.h"
#include "core/plan/memory_table.h"
#include "core/plan/speed_table.h"

namespace flyx::plan {

// LayerResidency is defined in core/plan/baked_state.h (exact fields: dense_on_device, resident_experts,
// kv_device_positions).

// One fill candidate: a dense weight block, one routed expert, or one per-layer KV position chunk.
// Plain data: bytes from the MemoryTable, timing from the SpeedTable + measured hit rates (no backend, no clock).
struct ResidencyBlock {
  enum class Kind { kDense, kExpert, kKvChunk };
  int layer = 0;
  Kind kind = Kind::kDense;
  int expert = -1;              // kExpert: expert index; else -1
  uint64_t bytes = 0;           // resident bytes this block takes
  double hit_rate = 1.0;        // per-round read fraction (KV: full=1.0, window=window/ctx, sparse=budget/ctx;
                                // dense: 1.0; experts: measured hit rate when has_measured_hit, else Section 6 bound)
  uint64_t kv_positions = 0;    // kKvChunk: how many K/V positions this chunk covers
  int top_k = 1;                // kExpert: MoE top_k for Section 6 physical upper bound
  int n_experts = 0;            // kExpert: total experts in this layer
  bool has_measured_hit = false;  // kExpert: true only when hit_rate comes from >= 2 measured router samples
  bool operator==(const ResidencyBlock&) const = default;
};

// Measured round-width distribution (fill-as-run, persisted with startup measurements). Empty = first load.
struct ResidencyRoundDist {
  int rows = 1;               // round width (1 + drafts)
  int accepted_tokens = 1;    // tokens this width commits
  uint64_t count = 0;         // rounds observed at this width
  bool operator==(const ResidencyRoundDist&) const = default;
};

// Plain-data inputs for choose_residency (no backend, no clock).
struct ResidencyInput {
  std::vector<ResidencyBlock> blocks;      // weight blocks + per-layer KV position chunks
  int n_layers = 0;                        // layer count (LayerResidency per layer out)
  uint64_t vram_budget_bytes = 0;          // total VRAM for residency
  uint64_t workspace_bytes = 0;            // decode workspace to reserve first (draft-cap width fit only)
  uint64_t committed_state_bytes = 0;      // fixed non-KV committed state to reserve first
  std::vector<ResidencyRoundDist> dist;    // measured distribution; empty = first load (declared plain decode)
  int draft_cap_rows = 1;                  // draft-length cap: checks workspace fit only, never average width
  // Layout restrictions of the execution interface. Cap-based open exposes a dense prefix
  // and one common expert limit (clamped to each MoE layer's width).
  bool dense_prefix_only = false;
  bool uniform_moe_experts = false;
  std::optional<int> fixed_dense_prefix;
  std::optional<int> fixed_moe_expert_cap;
  bool operator==(const ResidencyInput&) const = default;
};

struct ResidencyResult {
  bool ok = true;                      // false when any block's non-resident work has no measured SpeedTable scope
  std::vector<LayerResidency> layers;  // one per layer [0, n_layers)
  std::vector<std::string> missing_scopes;  // named missing SpeedTable scopes when ok == false
  std::string seam;                    // implementation name for trace/logs
  std::string note;                    // first-load declared scenario vs measured distribution (or refusal detail)
};

// Greedy fill by measured time saved per resident byte per committed token (offload-plan.md Section 9).
// Reserves workspace + fixed state first; competes weight blocks and per-layer KV chunks together using
// measured SpeedTable series only (never physics_estimate, never 0-sample rates; unmeasured refuses naming
// the missing scope). Pure: zero backend calls, zero clocks.
ResidencyResult choose_residency(const MemoryTable& table, const SpeedTable& speed, const ResidencyInput& in);

// v1 no-op re-split: leaves per-layer boundaries unchanged. The documented second implementation is
// Session::relayout (core/session/session.h: whole filled state down and back up, sequence remade, graphs
// recaptured, all measured); a backend in-place remap would make a third. Never claims mid-session re-split
// is impossible. Pure: no backend, no clock.
std::vector<LayerResidency> resplit(const std::vector<LayerResidency>& current, const ResidencyInput& in);

// Seam implementation name recorded for trace/logs.
inline const char* kResidencySeamName = "greedy_time_per_byte_per_token_v1";

}  // namespace flyx::plan
