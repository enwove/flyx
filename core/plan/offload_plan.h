// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// OffloadPlan (2D offload, Section 2 & 14): one rule from rows to plan to
// execution. Contains per-layer LayerPlan (covering transformer layers, embed,
// and head), pass width, prefill order, ordered moves_before / moves_after, and
// derived own_row_buffers. Pure plain data: zero backend calls, zero clocks.
#pragma once

#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

#include "core/interfaces/layer_work.h"

namespace flyx::plan {

// One layer's weights for this unit; embed and head are layers too (Section 2).
struct LayerPlan {
  bool dense_on_device = false;  // this layer's dense weights resident for the unit
  int resident_experts = 0;      // routed experts resident (MoE layers)
  interfaces::ColdExpertPath cold_path = interfaces::ColdExpertPath::gpu_reads_ram;
  bool operator==(const LayerPlan&) const = default;
};

// One ordered residency / workspace move step in MoveList (Section 2 & 3).
struct MoveStep {
  enum class Action {
    drop_dense_layer = 0,
    drop_experts = 1,
    bring_in_dense_layer = 2,
    bring_in_experts = 3,
    alloc_row_buffers = 4,
    free_row_buffers = 5,
    // Rebuild the sequence to lift the session rows cap (R3 choice 2b).
    // Runs FIRST in moves_before; priced from measured L1 series
    // (host_ram_stage state round-trip + session_relayout fixed cost +
    // graph capture when the wider shape lacks a cached graph).
    relayout_session = 6,
  };
  Action action = Action::drop_experts;
  int layer = -1;            // layer index (-1 for workspace row buffers)
  int from_experts = 0;      // expert moves: prior resident count
  int to_experts = 0;        // expert moves: target resident count
  uint64_t bytes = 0;        // bytes moved (0 when dropping an item with host copy) or workspace bytes
  bool has_host_copy = true; // true if a host copy exists (drop costs 0 transfer)
  bool ideal_pcie = false;   // true in Optimal plan when backend lacks runtime move primitive
  int rows_cap_to = 0;       // relayout_session: target session rows cap (new max_pass_rows)
  bool operator==(const MoveStep&) const = default;
};

// Ordered move list (Section 2 & 3):
// - moves_before: drop first, then bring items in, then allocate own_row_buffers.
// - moves_after: free own_row_buffers first, then drop, then bring items back.
struct MoveList {
  std::vector<MoveStep> steps;
  bool empty() const noexcept { return steps.empty(); }
  void clear() noexcept { steps.clear(); }
  bool operator==(const MoveList&) const = default;
};

struct OffloadPlan {
  std::vector<LayerPlan> layers;  // the layout L for this unit (transformer + embed + head)
  int rows_per_pass = 0;          // pass width w
  interfaces::PrefillOrder order = interfaces::PrefillOrder::pass_by_pass;
  MoveList moves_before;          // S -> L: per layer, what to drop and what to bring in, in order
  MoveList moves_after;           // L -> N, in order
  bool own_row_buffers = false;   // derived: workspace(w) exceeds the load's shared buffer
  bool operator==(const OffloadPlan&) const = default;
};

// Summary helpers over OffloadPlan::layers (never a substitute for per-layer data).
inline int plan_dense_layer_count(const OffloadPlan& p) noexcept {
  int count = 0;
  for (const auto& lp : p.layers) {
    if (lp.dense_on_device) ++count;
  }
  return count;
}

inline int plan_min_resident_experts(const OffloadPlan& p) noexcept {
  if (p.layers.empty()) return 0;
  int m = p.layers.front().resident_experts;
  for (const auto& lp : p.layers) m = std::min(m, lp.resident_experts);
  return m;
}

inline int plan_max_resident_experts(const OffloadPlan& p) noexcept {
  int m = 0;
  for (const auto& lp : p.layers) m = std::max(m, lp.resident_experts);
  return m;
}

inline interfaces::ColdExpertPath plan_cold_path(const OffloadPlan& p) noexcept {
  return p.layers.empty() ? interfaces::ColdExpertPath::gpu_reads_ram : p.layers.front().cold_path;
}

inline bool same_plan_layout(const OffloadPlan& a, const OffloadPlan& b) noexcept {
  return a.layers == b.layers && a.rows_per_pass == b.rows_per_pass && a.order == b.order &&
         a.own_row_buffers == b.own_row_buffers;
}

inline bool same_plan_graph_shape(const OffloadPlan& a, const OffloadPlan& b) noexcept {
  return a.layers == b.layers && a.rows_per_pass == b.rows_per_pass && a.order == b.order;
}

// Convenience builder for uniform test / legacy-adapter fixtures.
inline OffloadPlan make_uniform_plan(int n_layers, bool dense_on_device, int resident_experts, int rows_per_pass,
                                     interfaces::ColdExpertPath cold_path = interfaces::ColdExpertPath::gpu_reads_ram,
                                     interfaces::PrefillOrder order = interfaces::PrefillOrder::pass_by_pass,
                                     bool own_row_buffers = false) {
  OffloadPlan p;
  p.layers.assign(size_t(std::max(0, n_layers)), LayerPlan{dense_on_device, resident_experts, cold_path});
  p.rows_per_pass = rows_per_pass;
  p.order = order;
  p.own_row_buffers = own_row_buffers;
  return p;
}

// Canonical identity string for logs, samples, and the plan trace.
std::string make_placement_id(const OffloadPlan& p);

const char* move_action_name(MoveStep::Action a) noexcept;

}  // namespace flyx::plan
