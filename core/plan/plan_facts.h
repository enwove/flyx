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
  // Fix 3: chunks per copy for the hosted-copy staging (1 = whole-copy staging,
  // >1 = chunked through the ring). Returned WITH the pre-open memory quote
  // for the candidate layout (same call that quotes its bytes, since ring
  // bytes are in the bill), never a separate query requiring an open bm_.
  // Pre-open (no bm_): explicit opts win; auto (slots=0,chunks<=1) keeps whole
  // copies unless the switch says copies will be read, when the backend's
  // auto ring (2 slots, 16 chunks) is what keeps copies on the GPU.
  int copy_chunks_per_copy = 1;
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

// Fix 3: pre-open copy-ring geometry WITH the memory quote (same call, same
// layout, since ring bytes are in the bill). Pure, no backend calls, no
// clocks. Explicit opts win; auto (slots_opt<=0 or chunks_opt<=1) keeps whole
// copies (chunks=1, no ring) unless copies will be read (switch < max_ctx and
// hosted copies exist), when the backend's auto ring (2 slots, 16 chunks,
// whole=false) is what keeps copies on the GPU. Returns slots, slot bytes,
// chunks per copy, whole flag, and ring bytes. Never requires an open bm_.
struct PreopenCopyRingGeometry {
  int slots = 0;
  uint64_t slot_bytes = 0;
  int chunks_per_copy = 1;
  bool whole = true;
  uint64_t ring_bytes = 0;
};

inline PreopenCopyRingGeometry preopen_copy_ring_geometry(int max_ctx, uint64_t copy_bytes_per_pos,
                                                         int n_hosted_copies, int slots_opt,
                                                         int chunks_opt, int kv_switch) {
  PreopenCopyRingGeometry g;
  if (max_ctx <= 0 || copy_bytes_per_pos == 0 || n_hosted_copies <= 0) {
    return g;  // no hosted copies: whole (no ring), chunks=1
  }
  const bool copies_read = kv_switch < max_ctx;
  if (slots_opt > 0 && chunks_opt > 1) {
    // Explicit chunked staging through the ring.
    const uint64_t whole = copy_bytes_per_pos * uint64_t(std::max(0, max_ctx));
    const uint64_t chunk = (whole + uint64_t(chunks_opt) - 1) / uint64_t(chunks_opt);
    g.slots = slots_opt;
    g.slot_bytes = chunk;
    g.chunks_per_copy = chunks_opt;
    g.whole = false;
    g.ring_bytes = uint64_t(g.slots) * g.slot_bytes;
    return g;
  }
  if (!copies_read) {
    // Copies unread (switch at/above ctx): whole-copy staging, no ring.
    return g;
  }
  // Auto with copies read: backend's auto ring (2 slots, 16 chunks) is what
  // keeps copies on the GPU (kCopyChunksAuto). Whole=false, chunked.
  constexpr int kAutoSlots = 2;
  constexpr int kAutoChunks = 16;
  const uint64_t whole = copy_bytes_per_pos * uint64_t(std::max(0, max_ctx));
  const uint64_t chunk = (whole + uint64_t(kAutoChunks) - 1) / uint64_t(kAutoChunks);
  g.slots = kAutoSlots;
  g.slot_bytes = chunk;
  g.chunks_per_copy = kAutoChunks;
  g.whole = false;
  g.ring_bytes = uint64_t(g.slots) * g.slot_bytes;
  return g;
}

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

  // Scenario B numerics switch (Section 3, "The plan never chooses numerics"):
  // kv_full_precision_rows is the AUTO switch position (exact < switch, copy
  // past it). Set once per load BEFORE decode_layout from the engine's rule;
  // decode_layout never reads its own placement. Source is one of "flag"
  // (explicit --backend-opt strata_from=/kv_full_precision_rows=), 
  // "auto_fit_with_all_weights_resident" (Point 2 auto rule),
  // "exact_everywhere" (no low-bit copy, or rule reaches context limit), or
  // "unset_exact_everywhere" (new-planner auto load with no flag before
  // Point 2 lands; never use for new-vs-old comparisons).
  int kv_full_precision_rows = INT32_MAX;
  std::string kv_full_precision_rows_source = "unset_exact_everywhere";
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
