// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// PlanFacts and PlanState (2D offload, Section 2 & 14): all inputs to
// OffloadPlanner::pick_offload_plan and decode_layout are plain data and all
// are passed in. Pure plain data: zero backend calls, zero clocks.
#pragma once

#include <algorithm>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "core/interfaces/layer_work.h"
#include "core/plan/backend_abilities.h"
#include "core/plan/baked_state.h"
#include "core/plan/expert_touch.h"
#include "core/plan/offload_plan.h"
#include "core/plan/pass_pricer.h"
#include "core/plan/speed_table.h"
#include "core/plan/split_passes.h"

namespace flyx::plan {

// The count a layer can hold of the `count` a uniform plan names: all of its `experts` when the count reaches them,
// else the largest multiple of the layer's `quantum` (experts per move unit) not above it. Layers of different expert
// shapes end a unit on different counts, so one count for every layer means each layer's own below it.
inline int expert_count_on_unit(int count, int experts, int quantum) {
  if (experts <= 0) return 0;
  if (count >= experts) return experts;
  const int q = quantum > 1 ? quantum : 1;
  return count <= 0 ? 0 : count / q * q;
}

// Per-layer memory description in PlanFacts (transformer layers, embed, head).
struct PlanLayerMemory {
  interfaces::LayerKind kind = interfaces::LayerKind::transformer;
  int layer_index = 0;
  uint64_t dense_bytes = 0;
  bool dense_has_host_copy = true;
  HostMemoryClass dense_host_class = HostMemoryClass::pinned;
  bool dense_on_disk = false;
  bool direct_weight_access = false;  // true for embed/head direct host reads (not streamed on ring)
  int shared_residency_layer = -1;    // >= 0: tied weights sharing residency with another layer
  int experts = 0;
  int top_k = 0;
  uint64_t one_expert_bytes = 0;
  int expert_move_granularity = 1;    // experts per move unit (>= 1)
  bool experts_movable = true;        // false: the load kept every expert on the device and mapped none (no count can change)
  bool expert_has_host_copy = true;
  HostMemoryClass expert_host_class = HostMemoryClass::pinned;
  bool expert_on_disk = false;
  bool has_kv = false;
  uint64_t kv_bytes_per_pos = 0;
  int sliding_window = 0;             // > 0: sliding-window ring size
  int qsa_sparse_positions = 0;       // > 0: sparse QSA kept positions per row
  double embed_row_bytes = 0.0;       // bytes read per row when embed is on host
  std::vector<std::pair<int, uint64_t>> expert_device_pages_by_count;  // cumulative movable device bytes at each count
  std::vector<std::pair<int, uint64_t>> unbacked_expert_bytes_by_count;
  uint64_t expert_unbacked_move_bytes(int from, int to) const {
    uint64_t high = 0, low = 0;
    for (const auto& [count, bytes] : unbacked_expert_bytes_by_count) {
      if (count == from) high = bytes;
      if (count == to) low = bytes;
    }
    return high - std::min(high, low);
  }
  int previous_expert_count(int count) const {
    if (expert_device_pages_by_count.empty()) return (count - 1) / std::max(1, expert_move_granularity) *
                                                    std::max(1, expert_move_granularity);
    const auto it = std::lower_bound(expert_device_pages_by_count.begin(), expert_device_pages_by_count.end(), count,
                                     [](const auto& point, int value) { return point.first < value; });
    return it == expert_device_pages_by_count.begin() ? 0 : std::prev(it)->first;
  }
  uint64_t expert_move_bytes(int from, int to) const {
    const auto hi = std::max(from, to), lo = std::min(from, to);
    const auto bytes_at = [&](int count) -> std::optional<uint64_t> {
      for (const auto& [experts, bytes] : expert_device_pages_by_count)
        if (experts == count) return bytes;
      return std::nullopt;
    };
    const auto high = bytes_at(hi), low = bytes_at(lo);
    return high && low && *high >= *low ? *high - *low : uint64_t(hi - lo) * one_expert_bytes;
  }
  bool dense_movable = true;
  std::optional<double> dense_drop_ms;
  std::optional<double> dense_bring_in_ms;
  bool operator==(const PlanLayerMemory&) const = default;
};

struct WorkspaceSize {
  int rows_per_pass = 0;
  interfaces::PrefillOrder order = interfaces::PrefillOrder::pass_by_pass;
  uint64_t bytes = 0;
  int sub_rows = 0;
  uint64_t carried_bytes_per_row = 0;  // already included in the backend's exact byte quote
  bool operator==(const WorkspaceSize&) const = default;
};

// MemoryTable summary inside PlanFacts (plain copyable data).
struct PlanMemoryFacts {
  uint64_t version = 1;
  uint64_t vram_budget_bytes = 0;
  uint64_t pinned_ram_budget_bytes = 0;
  uint64_t pageable_ram_budget_bytes = 0;
  uint64_t ring_slot_bytes = 0;
  int weight_buffer_slots = 2;
  bool ring_slots_always_reserved = false;
  uint64_t fixed_scratch_bytes = 0;
  uint64_t committed_state_bytes = 0;
  int shared_row_buffers = 0;
  int max_ctx = 0;
  int committed_sessions = 1;
  int kv_chunk_positions = 64;
  int decode_draft_cap_rows = 1;
  // > 0: the widest pass the layout must leave room for beside decode's (a load asked for a pass width, or a startup
  // probe of wide passes): decode_layout reserves that width's workspace, so the experts it ranks out are the ones
  // that least cost decode, layer by layer.
  int reserve_pass_rows = 0;
  std::vector<PlanLayerMemory> layers;
  std::vector<WorkspaceSize> workspaces;
  std::vector<LayerStatic> layer_static;

  std::optional<uint64_t> workspace_bytes(int w, interfaces::PrefillOrder order) const noexcept {
    for (const auto& ws : workspaces) {
      if (ws.rows_per_pass == w && ws.order == order && ws.sub_rows == 0) return ws.bytes;
    }
    return std::nullopt;
  }

  // Returns layer_static for layer `l`, synthesizing defaults from `layers[l]`
  // when caller did not supply a separate `layer_static` entry.
  LayerStatic effective_layer_static(int l) const {
    if (l >= 0 && size_t(l) < layer_static.size()) return layer_static[size_t(l)];
    LayerStatic st;
    if (l >= 0 && size_t(l) < layers.size()) {
      const auto& lm = layers[size_t(l)];
      st.kind = lm.kind;
      st.experts = lm.experts;
      st.top_k = lm.top_k;
      st.kv_bytes_per_pos = double(lm.kv_bytes_per_pos);
      st.sliding_window = lm.sliding_window;
      st.weight_on_disk = lm.dense_on_disk || lm.expert_on_disk;
      st.weight_pageable_host = (lm.dense_host_class == HostMemoryClass::pageable);
      st.direct_weight_access = lm.direct_weight_access;
      st.shared_residency_layer = lm.shared_residency_layer;
      if (lm.dense_bytes > 0 && !lm.direct_weight_access) {
        st.stream_weight_bytes = double(lm.dense_bytes);
      }
    }
    return st;
  }

  bool operator==(const PlanMemoryFacts&) const = default;
};

struct DecodeRoundMixEntry {
  int round_width = 1;
  uint64_t rounds = 1;
  uint64_t accepted_tokens = 1;
  bool operator==(const DecodeRoundMixEntry&) const = default;
};

struct DecodeRoundMeasurement {
  std::vector<LayerPlan> layers;
  int round_width = 0;
  int highest_context = 0;
  double max_ms = 0.0;
  uint64_t samples = 0;
};

struct RouterLayerProfile {
  int layer = 0;
  // >= 0: measured per-expert hit rate (from >= 2 units); < 0: use Section 6 physical bound.
  double measured_expert_hit_rate = -1.0;
  bool operator==(const RouterLayerProfile&) const = default;
};

struct RouterTouchEntry {
  int layer = 0;
  int resident_experts = 0;
  ExpertTouchPoint point;
  bool operator==(const RouterTouchEntry&) const = default;
};

struct PlanRouterProfile {
  uint64_t version = 1;
  std::vector<RouterLayerProfile> layers;
  std::vector<RouterTouchEntry> touch_points;
  bool operator==(const PlanRouterProfile&) const = default;
};

// What changes rarely (Section 2): all plain data passed into OffloadPlanner and decode_layout.
struct PlanFacts {
  PlanMemoryFacts memory;
  SpeedTable speed_table;
  std::optional<BakedState::ResidentDecodeGraph> resident_decode_graph;
  PlanRouterProfile router_profile;
  BackendAbilities abilities;
  std::vector<DecodeRoundMixEntry> decode_round_mix;
  std::vector<DecodeRoundMeasurement> decode_round_measurements;
  uint64_t decode_round_mix_version = 1;
  std::optional<double> decode_retry_budget_fraction;
  double expert_donor_ms_per_byte = 0;

  // Pricing context (model work formulas & runtime dtypes/split rules).
  PassDtypes dtypes;
  int cpu_threads = 1;
  PassRules split_rules;
  int rows_max = 0;  // 0 -> derive from max_ctx / widest workspace width
  std::string drafter_config;
  std::vector<std::pair<std::string, std::string>> stage_kernels;
  LayerWorkIntoFn layer_work_into;
  LayerWorkFn layer_work;
  LayerWorkBranchPointsFn branch_points;
  std::optional<LayerWorkBranchPointsFn> branch_points_opt;

  // Where a transfer's time was never measured (a first startup, before its transfer scopes ran), price every byte the
  // same: items then rank by how often a round reads them alone, which the rate does not change while time grows
  // with bytes.  False: an unmeasured transfer refuses the layout (the default, whose ranking is by measured time).
  bool price_unmeasured_transfers_by_bytes = false;

  // Optional forced-layout hooks (0 / -1 = normal solver).
  int forced_width = 0;
  int forced_resident_layers = -1;
  // The leading dense transformer layers (in forced_resident_layers' ordinals) that stay on the device whatever the
  // solver prefers, the others its to place: a backend pins the layers holding adapters it carves into one allocation
  // (exec::adapter_resident_floor).  0: none.  With forced_resident_layers, the larger of the two is kept.
  int min_resident_layers = 0;
};

// A drafter can serve wide verification even if the current placement has
// only served plain rounds. Until it produces observations, reserve one
// accepted token for a full-cap verify round without assuming acceptance.
inline bool has_measured_verify_rounds(const PlanFacts& facts) {
  return std::any_of(facts.decode_round_mix.begin(), facts.decode_round_mix.end(), [](const auto& entry) {
        return entry.round_width > 1 && entry.rounds > 0;
  });
}

inline std::vector<DecodeRoundMixEntry> decode_rounds(const PlanFacts& facts) {
  auto mix = facts.decode_round_mix;
  const int width = std::max(1, facts.memory.decode_draft_cap_rows);
  if (width > 1 && !has_measured_verify_rounds(facts)) return {{width, 1, 1}};
  if (mix.empty()) mix.push_back({1, 1, 1});
  return mix;
}

// What is in place now (Section 2): current residency S, open sessions' KV,
// captured graphs, and target next-unit state N.
struct PlanState {
  uint64_t version = 1;
  std::vector<LayerResidency> residency;             // S: one per layer (embed and head included)
  std::vector<std::vector<int>> session_kv_layouts;  // open sessions' per-layer kv_device_positions
  SessionKvState session_kv;                        // filled positions for this lookup
  std::vector<std::vector<bool>> session_kv_mirror_to_host;
  std::vector<std::vector<double>> session_kv_host_copy_bytes_per_pos;
  std::vector<OffloadPlan> cached_graph_plans;       // captured graphs
  std::vector<LayerResidency> next_unit_residency;   // N: state the next unit needs (empty -> residency)

  const std::vector<LayerResidency>& effective_next() const noexcept {
    return next_unit_residency.empty() ? residency : next_unit_residency;
  }

  bool operator==(const PlanState&) const = default;
};

// Helper: builds Moves (S -> L) and (L -> N) in canonical order:
// - moves_before: drop first, then bring items in, then alloc_row_buffers (if own_row_buffers).
// - moves_after: free_row_buffers first (if own_row_buffers), then drop, then bring items back.
// When `mark_ideal_pcie` is true, moves that lack a backend runtime primitive in `abilities`
// are marked `ideal_pcie = true`.
MoveList build_moves_before(const std::vector<LayerResidency>& from_S, const std::vector<LayerPlan>& to_L,
                            const PlanFacts& facts, bool own_row_buffers, uint64_t workspace_bytes,
                            bool mark_ideal_pcie = false);

MoveList build_moves_after(const std::vector<LayerPlan>& from_L, const std::vector<LayerResidency>& to_N,
                           const PlanFacts& facts, bool own_row_buffers, uint64_t workspace_bytes,
                           bool mark_ideal_pcie = false);

}  // namespace flyx::plan
