// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// PlanFacts and PlanState (2D offload, Section 2 & 14): all inputs to
// OffloadPlanner::pick_offload_plan and decode_layout are plain data and all
// are passed in. Pure plain data: zero backend calls, zero clocks.
#pragma once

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
#include "core/plan/refine_fetch.h"
#include "core/plan/speed_table.h"
#include "core/plan/split_passes.h"

namespace flyx::plan {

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
  bool expert_has_host_copy = true;
  HostMemoryClass expert_host_class = HostMemoryClass::pinned;
  bool expert_on_disk = false;
  bool has_kv = false;
  uint64_t kv_bytes_per_pos = 0;
  // Scenario B low-bit copy staging (STRATA/AUTO; never a plan choice):
  // hosted copy bytes staged from host per round position (0: no hosted copy),
  // refinement selection parameters (shared backend selection function), and
  // pageable KV ring H2D bytes per pass (0: ring inactive).
  uint64_t host_copy_bytes_per_pos = 0;
  interfaces::LayerPlacementInput::RefineSelection refine_selection;
  uint64_t pageable_ring_bytes_per_pass = 0;
  // Copy-ring chunks for this layer's hosted copy (> 1: staged chunked).
  int copy_chunks = 1;
  int sliding_window = 0;             // > 0: sliding-window ring size
  int qsa_sparse_positions = 0;       // > 0: sparse QSA kept positions per row
  double embed_row_bytes = 0.0;       // bytes read per row when embed is on host
  bool operator==(const PlanLayerMemory&) const = default;
};

struct WorkspaceSize {
  int rows_per_pass = 0;
  interfaces::PrefillOrder order = interfaces::PrefillOrder::pass_by_pass;
  uint64_t bytes = 0;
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
  // Scenario B copy ring (one ring mechanism, copy instance): planner-visible
  // facts. Slot count/chunks from explicit backend opts (strata_copy_slots /
  // strata_copy_chunks); slot bytes sized by the engine from planner-visible
  // copy bytes when chunked (backend-reported geometry overrides when
  // available, GPU phase). Counted in the VRAM constraint under "ring slots
  // for streamed items" when a hosted copy stages chunked.
  int copy_ring_slots = 0;
  uint64_t copy_ring_slot_bytes = 0;
  uint64_t fixed_scratch_bytes = 0;
  uint64_t committed_state_bytes = 0;
  int shared_row_buffers = 0;
  int max_ctx = 0;
  int committed_sessions = 1;
  int kv_chunk_positions = 64;
  int decode_draft_cap_rows = 1;
  std::vector<PlanLayerMemory> layers;
  std::vector<WorkspaceSize> workspaces;
  std::vector<LayerStatic> layer_static;

  std::optional<uint64_t> workspace_bytes(int w, interfaces::PrefillOrder order) const noexcept {
    for (const auto& ws : workspaces) {
      if (ws.rows_per_pass == w && ws.order == order) return ws.bytes;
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

// Scenario B refinement fetch profile: backend refine_fetches counter means
// per layer and row count, fed into RefineFetchSource at pricer build (same
// pattern as router touch points; Section 6 two-rule tightening).
struct PlanRefineProfile {
  struct TouchEntry {
    int layer = 0;
    RefineFetchPoint point;
    bool operator==(const TouchEntry&) const = default;
  };
  uint64_t version = 1;
  std::vector<TouchEntry> touch_points;
  bool operator==(const PlanRefineProfile&) const = default;
};

// What changes rarely (Section 2): all plain data passed into OffloadPlanner and decode_layout.
struct PlanFacts {
  PlanMemoryFacts memory;
  SpeedTable speed_table;
  std::optional<BakedState::ResidentDecodeGraph> resident_decode_graph;
  PlanRouterProfile router_profile;
  PlanRefineProfile refine_profile;
  BackendAbilities abilities;
  std::vector<DecodeRoundMixEntry> decode_round_mix;
  uint64_t decode_round_mix_version = 1;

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

  // Optional forced-layout hooks (0 / -1 = normal solver).
  int forced_width = 0;
  int forced_resident_layers = -1;
  // Scenario B forced-neighbour overrides for decode_layout R0 (test/CLI only;
  // empty = solver decides). One more layer out / one more copy in (and the
  // reverse) are expressed as R0 variants; the runner prices and runs those.
  std::vector<int> forced_copy_on_device;      // per-layer 0/1: this layer's low-bit copy on device
  std::vector<int> forced_kv_device_positions;  // per-layer: this layer's KV device boundary
  // Solo-vs-joint R0 variants: weights_only streams weights only (copies and
  // exact KV forced resident); kv_copy_only stages KV and copies only (dense
  // weights forced resident). off = normal competition.
  enum class DecodeSoloMode { off = 0, weights_only = 1, kv_copy_only = 2 };
  DecodeSoloMode decode_solo_mode = DecodeSoloMode::off;
};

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
