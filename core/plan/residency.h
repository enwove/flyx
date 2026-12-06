// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Per-layer residency selection & re-split (2D offload Sections 7, 9, 13):
//   - choose_residency: greedy fill over per-layer blocks (weights and KV
//     position chunks) by measured time saved per byte per committed token from
//     SpeedTable and the persisted (round_width, accepted_tokens) distribution.
//     When no distribution exists, uses the declared scenario "plain decode:
//     1 row, 1 token per round" and records used_plain_decode_prior = true.
//   - resplit: v1 no-op (admission-only boundary); Session::relayout is
//     documented as the second implementation when VRAM frees or tightens.
// Pure C++: zero backend calls, zero clocks.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "core/plan/baked_state.h"
#include "core/plan/speed_table.h"

namespace flyx::plan {

struct ResidencyRoundSample {
  int round_width = 1;
  uint64_t rounds = 1;
  uint64_t accepted_tokens = 1;
  bool operator==(const ResidencyRoundSample&) const = default;
};

struct ResidencyLayerSpec {
  int experts = 0;
  int top_k = 0;
  uint64_t dense_layer_bytes = 0;
  uint64_t one_expert_bytes = 0;
  uint64_t kv_bytes_per_pos = 0;
  int window = 0;                // >0: sliding-window ring size
  int qsa_sparse_positions = 0;  // >0: sparse QSA kept positions per row
  double expert_hit_rate = -1.0; // <0: derive min(1, top_k / experts)
  bool operator==(const ResidencyLayerSpec&) const = default;
};

struct ResidencyPolicyRequest {
  int max_ctx = 0;
  int kv_chunk_positions = 64;
  uint64_t free_vram_bytes = 0;
  uint64_t decode_workspace_bytes = 0;
  uint64_t fixed_state_bytes = 0;
  bool admission_kv_only = false;  // true at admission: keep weights fixed, choose per-layer KV boundaries
  std::vector<LayerResidency> base_residency;
  std::vector<ResidencyLayerSpec> layers;
  std::vector<ResidencyRoundSample> round_distribution;
  bool operator==(const ResidencyPolicyRequest&) const = default;
};

struct ResidencyPolicyReport {
  bool ok = false;
  std::string refusal_reason;
  std::string missing_scope;
  bool used_plain_decode_prior = false;
  std::string declared_scenario;
  uint64_t reserved_bytes = 0;
  uint64_t vram_used_bytes = 0;
  uint64_t kv_device_bytes = 0;
  uint64_t kv_host_bytes = 0;
  int admitted_ctx = 0;
};

inline const char* choose_residency_implementation_name() { return "greedy_time_saved_per_byte_per_token"; }
inline const char* resplit_implementation_name() { return "v1_noop_admission_only"; }

// Section 13 seam: per-layer residency selection (load R0 & admission KV).
std::vector<LayerResidency> choose_residency(const ResidencyPolicyRequest& req, const SpeedTable& speed,
                                             ResidencyPolicyReport* report = nullptr);

// Section 13 seam: mid-session KV boundary re-split when VRAM frees or tightens.
// v1 implementation is a no-op (boundaries remain fixed at admission).
// Second implementation (no backend change needed): Session::relayout
// (core/session/session.h: detach saves state snapshot to host RAM -> attach
// creates sequence with new per-layer flyx_seq_layout -> loads snapshot),
// priced by whole filled state down and back up plus fixed relayout_ms,
// conditioned on host snapshot room and payback within committed tokens.
struct ResplitRequest {
  std::vector<LayerResidency> current;
  uint64_t free_vram_bytes = 0;
  uint64_t free_host_snapshot_bytes = 0;
  int committed_remaining_tokens = 0;
};

struct ResplitResult {
  bool moved = false;
  std::string implementation = resplit_implementation_name();
  std::string reason = "v1_noop_admission_only";
  std::vector<LayerResidency> next;
};

ResplitResult resplit(const ResplitRequest& req, const SpeedTable& speed);

}  // namespace flyx::plan
