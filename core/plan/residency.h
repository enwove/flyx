// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Per-layer residency seam (offload-plan.md Sections 7, 9, 13): LayerResidency, choose_residency, resplit.
// Pure: plain data in/out, zero backend calls, zero clocks. One implementation, dedicated unit tests.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "core/plan/memory_table.h"
#include "core/plan/speed_table.h"

namespace flyx::plan {

// Per-layer residency (offload-plan.md Sections 7 & 14, exact fields & names).
struct LayerResidency {
  bool dense_on_device = false;  // whole-layer weights (gpu_layers), fixed at load
  int resident_experts = 0;      // routed experts on the device (MoE layers)
  int kv_device_positions = 0;   // this layer's K/V positions [0, n) on the device
  bool operator==(const LayerResidency&) const = default;
};

// One fill candidate: a dense weight block, one routed expert, or one per-layer KV position chunk.
// Plain data: bytes from the MemoryTable, timing from the SpeedTable + measured hit rates (no backend, no clock).
struct ResidencyBlock {
  enum class Kind { kDense, kExpert, kKvChunk };
  int layer = 0;
  Kind kind = Kind::kDense;
  int expert = -1;              // kExpert: expert index; else -1
  uint64_t bytes = 0;           // resident bytes this block takes
  double hit_rate = 1.0;        // per-round probability this block is read when non-resident (experts: routing;
                                // KV/d dense: 1.0, read every round)
  uint64_t kv_positions = 0;    // kKvChunk: how many K/V positions this chunk covers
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
  uint64_t committed_state_bytes = 0;      // total committed context state to reserve first
  std::vector<ResidencyRoundDist> dist;    // measured distribution; empty = first load (declared plain decode)
  int draft_cap_rows = 1;                  // draft-length cap: checks workspace fit only, never average width
  bool operator==(const ResidencyInput&) const = default;
};

struct ResidencyResult {
  std::vector<LayerResidency> layers;  // one per layer [0, n_layers)
  std::string seam;                    // implementation name for trace/logs
  std::string note;                    // first-load declared scenario vs measured distribution
};

// Greedy fill by measured time saved per resident byte per committed token (offload-plan.md Section 9).
// Reserves workspace + committed state first; on first load uses the declared "plain decode: 1 row, 1 token
// per round" scenario and notes it. Zero tuned constants. Pure: reads MemoryTable entries (bytes) and the
// SpeedTable PCIe series (transfer time); never calls the backend, never reads a clock.
ResidencyResult choose_residency(const MemoryTable& table, const SpeedTable& speed, const ResidencyInput& in);

// v1 no-op re-split: leaves per-layer boundaries unchanged. The documented second implementation is
// Session::relayout (core/session/session.h: whole filled state down and back up, sequence remade, graphs
// recaptured, all measured); a backend in-place remap would make a third. Never claims mid-session re-split
// is impossible. Pure: no backend, no clock.
std::vector<LayerResidency> resplit(const std::vector<LayerResidency>& current, const ResidencyInput& in);

// Seam implementation name recorded for trace/logs.
inline const char* kResidencySeamName = "greedy_time_per_byte_per_token_v1";

}  // namespace flyx::plan
