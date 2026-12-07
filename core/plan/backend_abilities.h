// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// BackendAbilities (2D offload, Section 2 & 3): plain-data report of what the
// backend can place, move, lower, and capture. core/plan assumes none of
// these; core/exec populates it from the backend API.
#pragma once

#include <cstdint>
#include <vector>

#include "core/interfaces/layer_work.h"

namespace flyx::plan {

struct BackendAbilities {
  uint64_t version = 1;
  bool place_whole_layer_at_load = true;
  bool move_whole_layer_at_runtime = false;
  bool place_embed_head_at_load = true;
  bool move_embed_head_at_runtime = false;
  bool move_experts_at_runtime = false;
  bool per_layer_expert_counts = false;          // runtime per-layer expert counts
  bool per_layer_expert_counts_at_load = false;  // load-time per-layer expert counts
  bool per_layer_cold_path = false;
  bool dense_prefix_only_at_load = false;
  std::vector<interfaces::ColdExpertPath> supported_cold_paths = {interfaces::ColdExpertPath::gpu_reads_ram};
  std::vector<interfaces::PrefillOrder> supported_orders = {interfaces::PrefillOrder::pass_by_pass};
  int layer_by_layer_subpass_rows = 0;
  std::vector<int> kernel_widths;
  std::vector<int> graph_widths;
  int max_prefill_rows = 0;         // 0 = unbounded by backend (VRAM limits width)
  int max_live_prefill_rows = 0;    // widest pass-by-pass workspace at the opened placement
  uint64_t max_workspace_bytes = 0; // 0 = unbounded
  // Scenario B Fix 2 (Section 3): backend-reported KV device-position alignment
  // granule in BYTES (flyx_load_estimate::kv_mapping_granularity, e.g. VMM
  // piece size). core/plan never hardcodes it; decode_layout emits KV
  // boundaries only at multiples of the derived positions granule or at full
  // context. 0 = unknown (no alignment constraint).
  uint64_t kv_mapping_granularity_bytes = 0;
  bool operator==(const BackendAbilities&) const = default;
};

}  // namespace flyx::plan
