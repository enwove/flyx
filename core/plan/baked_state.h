// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Baked state (2D offload): everything a plan lookup reads that is not the
// unit itself. Section 5 of docs/design/offload-plan.md: a change means the
// table rebuilds. Pure plain data; core/exec fills it, core/plan only reads it.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "core/plan/offload_plan.h"

namespace flyx::plan {

// One layer's residency record (section 7): its dense weights, its routed
// experts, and its sequence state, handled as one record with one ledger.
struct LayerResidency {
  bool dense_on_device = false;  // whole-layer weights (gpu_layers), fixed at load
  int resident_experts = 0;      // routed experts on the device (MoE layers)
  int kv_device_positions = 0;   // this layer's K/V positions [0, n) on the device
  bool operator==(const LayerResidency&) const = default;
};

// Static per-layer model shape cached with the baked state (never a plan
// field, never a decision): lets layer_inputs_for build canonical explicit
// expert lists without reaching into the model.
struct LayerStatic {
  int experts = 0;               // routed experts of this MoE layer (0: dense)
  double kv_bytes_per_pos = 0;   // K/V bytes of one position of this layer
  bool operator==(const LayerStatic&) const = default;
};

struct BakedState {
  std::vector<LayerResidency> residency;  // R0: one LayerResidency per layer
  std::vector<std::vector<int>> session_kv_layouts;  // per open session, per-layer kv_device_positions
  std::vector<LayerStatic> layer_static;  // per-layer static model shape
  uint64_t memory_table_version = 0;
  uint64_t speed_table_version = 0;
  int cpu_threads = 1;
  // Drafter configuration (opaque version token from core/exec; any change
  // means the table rebuilds).
  std::string drafter_config;
  // Plans with a captured CUDA graph: a plan in this set pays no graph
  // capture on a move to it (MoveCost). Compared by OffloadPlan equality.
  std::vector<OffloadPlan> cached_graph_plans;
  bool operator==(const BakedState&) const = default;
};

inline bool has_cached_graph(const BakedState& baked, const OffloadPlan& plan) {
  for (const auto& p : baked.cached_graph_plans)
    if (p == plan) return true;
  return false;
}

}  // namespace flyx::plan
