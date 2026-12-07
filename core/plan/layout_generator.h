// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// LayoutGenerator & decode_layout (2D offload, Sections 3, 9, 13):
// Single solver for runtime (prefill/decode) layouts and load/admission
// decode_layout R0. Items (dense layer weights, routed expert chunks, embed,
// head, and at load/admission per-layer KV chunks) are ranked by time saved per
// resident byte and packed greedily into VRAM after workspace, ring slots,
// and committed fixed state.
//
// Pure plain data in and out: zero backend calls, zero clocks.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "core/plan/offload_plan.h"
#include "core/plan/plan_facts.h"
#include "core/plan/split_passes.h"
#include "core/plan/work_key.h"

namespace flyx::plan {

struct DecodeLayoutReport {
  bool ok = false;
  std::string refusal_reason;
  std::string missing_scope;
  bool used_plain_decode_prior = false;
  std::string seam = "ranked_by_time_saved_per_byte";
  uint64_t vram_budget_bytes = 0;
  uint64_t reserved_workspace_bytes = 0;
  uint64_t reserved_fixed_state_bytes = 0;
  uint64_t resident_weight_bytes = 0;
  uint64_t resident_kv_bytes = 0;
  // Scenario B: resident low-bit copy bytes (a subset of resident_weight_bytes).
  uint64_t resident_copy_bytes = 0;
  // Executable-vs-Optimal copy gap (Section 3): free per-layer copies would
  // keep optimal_copy_bytes; the backend-ordered count keeps resident_copy_bytes.
  uint64_t optimal_copy_bytes = 0;
  bool copy_prefix_gap = false;
  uint64_t vram_used_bytes = 0;
  int decode_width_max = 1;
  // Scenario B numerics switch (Section 3, Fix 1): the switch value R0 was
  // solved for and where it came from ("flag", "auto_fit_with_all_weights_resident",
  // "exact_everywhere", "unset_exact_everywhere"). Emitted on every load record.
  int kv_full_precision_rows = INT32_MAX;
  std::string kv_full_precision_rows_source = "unset_exact_everywhere";
  bool operator==(const DecodeLayoutReport&) const = default;
};

class LayoutGenerator {
 public:
  static const char* implementation_name();

  enum class SolveMode {
    executable,  // Restricted to facts.abilities
    optimal,     // Everything physically possible (missing runtime moves -> ideal_pcie)
  };

  struct Layout {
    int width = 0;
    interfaces::PrefillOrder order = interfaces::PrefillOrder::pass_by_pass;
    OffloadPlan plan;
    std::vector<std::string> kept_items;
    uint64_t resident_bytes = 0;
    uint64_t stream_bytes = 0;
    // Scenario B: per-pass H2D bus bytes over ALL classes on the single
    // upload queue (dense weights, cold experts, host KV reads, low-bit copy
    // staging, refinement pairs, pageable ring). transfer_ms prices exactly
    // these bytes; stream_bytes keeps its historical meaning (unique streamed
    // weight bytes) for compatibility.
    uint64_t bus_bytes_per_pass = 0;
    // Scenario B copy-ring bytes reserved in VRAM (slots x slot bytes) when a
    // hosted copy stages chunked through the ring.
    uint64_t copy_ring_bytes = 0;
    std::optional<double> transfer_ms = 0.0;
    std::string transfer_missing;
    uint64_t workspace_bytes = 0;
    uint64_t ring_bytes = 0;
    uint64_t kv_bytes = 0;
    uint64_t fixed_scratch_bytes = 0;
    bool fits_vram = false;
    SolveMode mode = SolveMode::executable;
    std::vector<std::string> missing_abilities;
    bool operator==(const Layout&) const = default;
  };

  struct RankedItem {
    enum class Kind { dense_layer, expert_chunk, bundled_expert_chunk };
    Kind kind = Kind::dense_layer;
    int layer = 0;
    int expert_offset = 0;
    int expert_count = 0;
    uint64_t bytes = 0;
    double time_saved_ms = 0.0;
    double score_per_byte = 0.0;
    bool in_S = false;
    bool in_N = false;
    bool movable = true;
    int tie_order = 0;
  };

  // Caller-reusable scratch buffers to make steady-state layout generation zero-alloc.
  struct LayoutScratch {
    std::vector<int> widths;
    std::vector<interfaces::PrefillOrder> orders;
    std::vector<RankedItem> items;
    std::vector<RankedItem> mandatory_items;
    std::vector<int> layer_resident_experts;
    std::vector<bool> layer_dense_on_device;
    std::vector<interfaces::ColdExpertPath> layer_cold_paths;
    std::vector<int> shared_owner;
    CompressedSplit split;
    std::vector<LayerResidency> next_residency_buf;

    void reserve(size_t n_layers, size_t max_expert_chunks = 64, size_t max_widths = 32, size_t max_passes = 64) {
      widths.reserve(std::max<size_t>(8, max_widths));
      orders.reserve(4);
      const size_t nl = std::max<size_t>(1, n_layers);
      items.reserve(nl + max_expert_chunks);
      mandatory_items.reserve(nl + max_expert_chunks);
      layer_resident_experts.reserve(nl);
      layer_dense_on_device.reserve(nl);
      layer_cold_paths.reserve(nl);
      shared_owner.reserve(nl);
      split.runs.reserve(std::max<size_t>(4, max_passes));
      next_residency_buf.reserve(nl);
    }
  };

  // Generates candidate layouts (L(w), w, order) for `key` under `mode`, writing
  // into `out` reusing `scratch` capacity.
  static void layouts_into(const PlanFacts& facts, const PlanState& state, const WorkKey& key,
                           const SplitInput& split, SolveMode mode, std::vector<Layout>& out,
                           LayoutScratch& scratch, std::string* missing = nullptr);

  // Convenience allocating entry points (Section 13 seam shape).
  static std::vector<Layout> layouts(const PlanFacts& facts, const PlanState& state, const WorkKey& key,
                                     const SplitInput& split, SolveMode mode = SolveMode::executable,
                                     std::string* missing = nullptr);

  static std::vector<Layout> layouts(const PlanFacts& facts, const PlanState& state,
                                     SolveMode mode = SolveMode::executable, std::string* missing = nullptr);
};

// Section 9: Compute decode layout R0 (and admission KV boundaries) by running the
// Section 3 solver on the steady decode unit (decode_round_mix or plain 1-row
// 1-token prior on first load). Pure: no backend calls, no clocks.
// mode selects Executable (one backend-ordered count of hosted copies, the
// form open_layout/flyx_seq_layout accept without an ABI bump; default) or
// Optimal (copies free per layer, for the gap record).
std::vector<LayerResidency> decode_layout(const PlanFacts& facts, DecodeLayoutReport* report = nullptr,
                                          LayoutGenerator::SolveMode mode = LayoutGenerator::SolveMode::executable);

}  // namespace flyx::plan
