// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Baked state (2D offload): everything a plan lookup reads that is not the
// unit itself. Section 5 of docs/design/offload-plan.md: a change means the
// table rebuilds. Pure plain data; core/exec fills it, core/plan only reads it.
#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "core/plan/offload_plan.h"
#include "core/plan/split_passes.h"

namespace flyx::plan {

// One layer's residency record (section 7): its dense weights, its routed
// experts, and its sequence state, handled as one record with one ledger.
struct LayerResidency {
  bool dense_on_device = false;  // whole-layer weights (gpu_layers), fixed at load
  int resident_experts = 0;      // routed experts on the device (MoE layers)
  int kv_device_positions = 0;   // this layer's K/V positions [0, n) on the device
  // Scenario B (section 9): this attention layer's low-bit copy resident on
  // the device (a whole copy at a time). Set by decode_layout's R0 fill;
  // admission translates it into per-cache copy_host.
  bool copy_on_device = false;
  bool operator==(const LayerResidency&) const = default;
};

// Static per-layer model shape and L2 byte/tier facts cached with the baked
// state (never a plan field, never a decision): lets layer_inputs_for build
// canonical explicit expert lists and lets the PassPricer overlay L2-quoted
// streaming bytes and memory classes without reaching into L2/models.
struct LayerStatic {
  int experts = 0;               // routed experts of this MoE layer (0: dense)
  int top_k = 0;                 // routed experts each row touches (MoE layers)
  double kv_bytes_per_pos = 0;   // K/V bytes of one position of this layer
  int sliding_window = 0;        // > 0: sliding-window attention layer
  bool write_kv_to_host = false;     // newly generated KV writes to host (PCIe D2H)
  bool weight_on_disk = false;       // non-resident weights live on disk
  bool weight_pageable_host = false; // non-resident weights stage from pageable RAM
  std::optional<double> stream_weight_bytes; // L2-quoted per-layer weight upload bytes
  std::optional<double> host_staging_bytes;  // L2-quoted host staging bytes (when weight_on_disk)
  std::optional<double> disk_read_bytes;     // L2-quoted disk read bytes (when weight_on_disk)
  bool has_host_kv_copy = false;             // separate hosted KV copy alongside primary KV
  double host_kv_copy_bytes_per_pos = 0;     // byte width per position of hosted KV copy (required > 0 when enabled)
  // Scenario B low-bit copy staging (STRATA/AUTO; never a plan choice):
  // refinement selection parameters (RefineSelection: engine numerics using
  // the shared backend selection function), and copy chunks per pass / ring
  // slots chunks cycle over. Fetches resolve per pass in the pricer.
  interfaces::LayerPlacementInput::RefineSelection refine_selection;
  int copy_chunks = 1;
  int copy_ring_slots = 0;
  // Section 5 items a-d per-layer static metadata exported by load/model:
  int weight_buffer_slot = -1;               // fixed LayerRing slot (>=0: explicit; <0: archived-block parity)
  std::optional<double> measured_cpu_cold_share;  // per-layer conditional CPU share for gpu_and_cpu
  interfaces::ColdExpertAccessMode cold_access_mode = interfaces::ColdExpertAccessMode::route_gather;
  bool separate_gate_up = false;
  double staged_gate_bytes = -1.0;
  double staged_up_bytes = -1.0;
  double staged_down_bytes = -1.0;
  int cold_backing_pages = 0;
  int stage_min_rows = 0;                    // >0: rows threshold switching mapped path to staged_projection_hold
  bool has_head_last_only = false;
  interfaces::LayerKind kind = interfaces::LayerKind::transformer;
  // Apply the layer's own placement even when the weight is host-mapped,
  // without scheduling a whole-weight layer upload.
  bool direct_weight_access = false;
  int shared_residency_layer = -1;  // two uses of the same weight table share one residency
  bool operator==(const LayerStatic&) const = default;
};

// Per-(resident_experts, layer) L2 upload byte overlay when a plan changes
// how much weight data a layer streams.
struct LayerUploadQuote {
  int resident_experts = 0;
  int layer = 0;
  bool weight_on_disk = false;
  bool weight_pageable_host = false;
  double weight_upload_bytes = 0;
  std::optional<double> host_staging_bytes;
  std::optional<double> disk_read_bytes;
  bool operator==(const LayerUploadQuote&) const = default;
};

// One L2-quoted residency-pair move size (section 3): evict (device to host;
// 0 bytes when the host copy exists, the backend's answer, never assumed) and
// reload (host to device), plus whether the move invalidates captured graphs.
// Populated from QuotedCandidate at table build; MoveCost reads it. Missing
// pair: unquoted, the move refuses.
struct MoveByteQuote {
  int from_experts = 0;  // resident experts before the move
  int to_experts = 0;    // resident experts after the move
  uint64_t evict_bytes = 0;
  uint64_t reload_bytes = 0;
  bool invalidates_graph = false;
  bool operator==(const MoveByteQuote&) const = default;
};

struct BakedState {  struct ResidentDecodeGraph {
    KernelScope scope;
    bool embed_on_device = false;
    bool operator==(const ResidentDecodeGraph&) const = default;
  };

  // Scenario B numerics switch (offload-plan.md Sec 3 & Sec 9): exact below
  // the switch crosses in full, exact at/past it only via refine_fetch.
  // INT32_MAX (or >= ctx) means exact everywhere. Threaded into
  // LayerPlacementInput by layer_inputs_for; never a tuned constant.
  int kv_full_precision_rows = INT32_MAX;

  std::vector<LayerResidency> residency;      // start residency (R0 today): one LayerResidency per layer
  std::vector<LayerResidency> end_residency;  // target return residency (empty -> defaults to residency)
  std::vector<std::vector<int>> session_kv_layouts;  // per open session, per-layer kv_device_positions
  // Scope of the loaded dense model's plain resident decode graph. Empty
  // unless the engine and probe agree on the graph's execution layout.
  std::optional<ResidentDecodeGraph> resident_decode_graph;
  // Optional per open session, per-layer host-mirror flag and hosted copy byte
  // width per position (true ONLY for a session whose own layout maintains a
  // separate hosted KV copy on that layer; never broadcast from a batch-wide
  // layer flag onto GPU-only requests, and requires > 0 bytes/pos when true).
  std::vector<std::vector<bool>> session_kv_mirror_to_host;
  std::vector<std::vector<double>> session_kv_host_copy_bytes_per_pos;
  std::vector<LayerStatic> layer_static;  // per-layer static model shape
  uint64_t memory_table_version = 0;
  uint64_t speed_table_version = 0;
  int cpu_threads = 1;
  // Drafter configuration (opaque version token from core/exec; any change
  // means the table rebuilds).
  std::string drafter_config;
  // Section 5e (Scenario B): refuse passes with concurrent H2D+D2H demand
  // when no joint ConcurrentRamProfile is measured, instead of silently
  // pricing free bidirectional overlap. Default off (current behavior).
  bool require_joint_h2d_d2h = false;
  // L2-quoted per-residency-pair move sizes (one entry per directed pair).
  std::vector<MoveByteQuote> move_bytes;
  // L2-quoted per-(plan residency, layer) streaming byte overlays.
  std::vector<LayerUploadQuote> layer_upload_quotes;
  // The load's shared row buffers' width (prefill_chunk at load): a candidate
  // wider than this needs row buffers of its own (own_row_buffers). 0 =
  // unknown (candidates refuse: the flag changes execution).
  int shared_row_buffers = 0;
  // Hard pass-splitting rules the price and the executor share (prefill_align,
  // seq_limits, fresh_passes/first_long_pass region).
  PassRules split_rules;
  // Plans with a captured CUDA graph: a plan in this set pays no graph
  // capture on a move to it (MoveCost). Compared by (layers, rows, order).
  std::vector<OffloadPlan> cached_graph_plans;
  // Exact destination graph plan at end_residency for return graph-capture checks
  // (when unset, return checks the departing plan's shape at end_residency).
  std::optional<OffloadPlan> return_graph_plan;
  // Exact L2 candidate_id of the baked start_residency and end_residency
  // (used by CandidateSource::enumerate to enforce exact source/destination
  // edge identity on both outward and return L2 quotes).
  std::optional<std::string> start_candidate_id;
  std::optional<std::string> end_candidate_id;

  int layer_count() const {
    size_t count = residency.size();
    while (count < layer_static.size() && layer_static[count].shared_residency_layer >= 0) ++count;
    return int(count);
  }

  LayerResidency residency_for(int layer) const {
    if (layer >= 0 && size_t(layer) < layer_static.size() && layer_static[size_t(layer)].shared_residency_layer >= 0)
      layer = layer_static[size_t(layer)].shared_residency_layer;
    return layer >= 0 && size_t(layer) < residency.size() ? residency[size_t(layer)] : LayerResidency{};
  }

  const std::vector<LayerResidency>& effective_end_residency() const {
    return end_residency.empty() ? residency : end_residency;
  }

  const std::optional<std::string>& effective_end_candidate_id() const {
    return end_candidate_id.has_value() ? end_candidate_id : start_candidate_id;
  }

  // Validates resident expert index partition once (disjoint and covering
  // 0..n_experts-1). Used at BakedState / placement setup instead of per price.
  static bool validate_expert_index_partition(int n_experts, std::span<const int> gpu_experts,
                                              std::span<const int> cold_experts, std::string* err = nullptr) {
    if (n_experts < 0) {
      if (err) *err = "invalid expert count: negative n_experts";
      return false;
    }
    if (n_experts == 0) {
      if (!gpu_experts.empty() || !cold_experts.empty()) {
        if (err) *err = "invalid expert residency: dense layer has expert indices";
        return false;
      }
      return true;
    }
    std::array<char, 512> seen_stack{};
    std::vector<char> seen_heap;
    char* seen = seen_stack.data();
    if (n_experts > int(seen_stack.size())) {
      seen_heap.assign(size_t(n_experts), 0);
      seen = seen_heap.data();
    }
    for (int g : gpu_experts) {
      if (g < 0 || g >= n_experts || seen[size_t(g)]) {
        if (err) *err = "invalid expert residency: duplicate or out-of-range gpu expert index";
        return false;
      }
      seen[size_t(g)] = 1;
    }
    for (int c : cold_experts) {
      if (c < 0 || c >= n_experts || seen[size_t(c)]) {
        if (err) *err = "invalid expert residency: duplicate or out-of-range cold expert index";
        return false;
      }
      seen[size_t(c)] = 2;
    }
    for (int e = 0; e < n_experts; ++e) {
      if (!seen[size_t(e)]) {
        if (err) *err = "invalid expert residency: incomplete expert partition";
        return false;
      }
    }
    return true;
  }

  // Validates per-layer resident expert counts and bounds once when BakedState
  // is built (never repeated per price).
  bool validate_expert_residency(std::string* err = nullptr) const {
    const size_t n_layers = residency.size();
    for (size_t l = 0; l < n_layers; ++l) {
      const bool has_static = (l < layer_static.size());
      const int experts = has_static ? layer_static[l].experts : 0;
      if (has_static && experts < 0) {
        if (err) *err = "invalid baked state: negative expert count on layer " + std::to_string(l);
        return false;
      }
      if (residency[l].resident_experts < 0 ||
          (has_static && experts > 0 && residency[l].resident_experts > experts)) {
        if (err) *err = "invalid baked state: resident_experts out of range on layer " + std::to_string(l);
        return false;
      }
      if (!end_residency.empty() && l < end_residency.size()) {
        const int end_r = end_residency[l].resident_experts;
        if (end_r < 0 || (has_static && experts > 0 && end_r > experts)) {
          if (err) *err = "invalid baked state: end resident_experts out of range on layer " + std::to_string(l);
          return false;
        }
      }
    }
    return true;
  }

  // Exact per-layer KV device-position boundary for `session`. Returns nullopt
  // when `session` or `layer` is missing/unknown (NEVER silently falls back to
  // the base residency KV split).
  std::optional<int> session_kv_device_positions(uint64_t session, int layer) const {
    if (session < session_kv_layouts.size() && layer >= 0 &&
        size_t(layer) < session_kv_layouts[size_t(session)].size()) {
      return std::max(0, session_kv_layouts[size_t(session)][size_t(layer)]);
    }
    return std::nullopt;
  }

  bool has_session_kv_layout(uint64_t session) const {
    return session < session_kv_layouts.size() && session_kv_layouts[size_t(session)].size() >= residency.size();
  }

  bool session_kv_mirrors_to_host(uint64_t session, int layer) const {
    if (session < session_kv_mirror_to_host.size() && layer >= 0 &&
        size_t(layer) < session_kv_mirror_to_host[size_t(session)].size()) {
      return session_kv_mirror_to_host[size_t(session)][size_t(layer)];
    }
    return false;
  }

  double session_kv_host_copy_width(uint64_t session, int layer) const {
    if (session < session_kv_host_copy_bytes_per_pos.size() && layer >= 0 &&
        size_t(layer) < session_kv_host_copy_bytes_per_pos[size_t(session)].size()) {
      return session_kv_host_copy_bytes_per_pos[size_t(session)][size_t(layer)];
    }
    return 0.0;
  }

  bool operator==(const BakedState&) const = default;
};

inline bool has_cached_graph(const BakedState& baked, const OffloadPlan& plan) {
  for (const auto& p : baked.cached_graph_plans)
    if (same_plan_graph_shape(p, plan)) return true;
  return false;
}

}  // namespace flyx::plan
