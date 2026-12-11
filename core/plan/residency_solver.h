// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Prefill residency solver over a model's resource manifest and walk (core/plan/resource_walk.h).
//
// Given a manifest, real memory budgets (held VRAM, pinned host RAM, available private host RAM), measured speeds
// (per-step GPU compute time from SpeedTable, measured pinned PCIe H2D/D2H rates, measured CPU pageable->pinned
// staging rate, optional VMM cost model), and which objects another session phase (e.g. decode layout) moves off the
// GPU, solves per weight object:
//   - resident for the pass vs streamed;
//   - for streamed weights: pinned vs pageable host home;
//   - ring depth (pull_ahead, stage_ahead).
//
// Constraints (exact walk formulas):
//   held_vram_bytes        = walk.arena_peak_bytes <= budgets.device_bytes
//   pinned_peak_bytes      = walk.host_peak_bytes  <= budgets.pinned_bytes
//   private_host_ram_bytes = walk.host_peak_bytes + walk.pageable_bytes <= budgets.ram_bytes
//
// Objective: minimum priced prefill pass makespan under the exact three-timeline ring overlap model of StepExecutor
// (CPU staging thread, PCIe copy stream for H2D pulls and D2H write-backs, GPU compute stream, plus per-step VMM),
// with deterministic physical tie-breaking on total transferred + staged bytes and private host RAM.
//
// Pure C++ in core/plan: knows no model family, layer kind special cases, or backend internals.
#pragma once

#include <cstdint>
#include <functional>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "core/interfaces/layer_work.h"
#include "core/interfaces/resource_manifest.h"
#include "core/plan/hand_plan.h"
#include "core/plan/resource_walk.h"
#include "core/plan/speed_table.h"

namespace flyx::plan {

// Counts how each GPU stage in extract_prefill_step_speeds was priced from SpeedTable.
struct SpeedExtractionStats {
  int exact_stages = 0;               // exact measured point in SpeedTable
  int interpolated_stages = 0;        // bracketed two-rule bound between measured points
  int extrapolated_rows_stages = 0;   // roofline affine continuation above max measured rows
  int extrapolated_ctx_stages = 0;    // affine continuation above max measured context_pos
  int extrapolated_attn_split_stages = 0;  // causal split across max_ctx_rows (with affine ctx if needed)
};

// Measured hardware speeds used to price one walk pass.
struct PrefillStepSpeeds {
  std::vector<double> step_compute_ms;   // GPU compute time per manifest step (from SpeedTable)
  double pcie_h2d_bytes_per_ms = 0.0;    // measured pinned PCIe H2D rate (B/ms)
  double pcie_d2h_bytes_per_ms = 0.0;    // measured pinned PCIe D2H rate (B/ms)
  double stage_bytes_per_ms = 0.0;       // measured CPU pageable->pinned staging rate (B/ms)
  double decode_pageable_copy_bytes_per_ms = 0.0;  // multi-thread CPU pageable->pinned copy-back rate (0 = stage rate)
  double host_ddr_bytes_per_ms = 0.0;    // aggregate host DDR ceiling for concurrent stage + PCIe DMA conservation (0 = off)
  std::optional<VmmCostModel> vmm;       // optional measured per-granule VMM costs (PagedRuntime::probe_vmm_cost)
  SpeedExtractionStats stats;
};

// Caller-supplied model work callback for one step at (rows, context_pos); keeps core/plan independent of models/.
using StepWorkFn = std::function<std::optional<interfaces::LayerWork>(int step_index, int rows, int context_pos)>;

// Populates PrefillStepSpeeds from a measured SpeedTable (via TimeSource) and a model's layer_work callback.
// Returns false with an error naming any unmeasured scope.
bool extract_prefill_step_speeds(const interfaces::ResourceManifest& manifest, const SpeedTable& speed,
                                 const StepWorkFn& step_work, double stage_bytes_per_ms,
                                 const std::optional<VmmCostModel>& vmm, PrefillStepSpeeds* out,
                                 std::string* err = nullptr);

// Priced timeline and breakdown for one step of the walk.
struct StepTiming {
  int step_index = 0;
  double compute_ms = 0.0;           // GPU compute time (plus in-place host_read time if any)
  double h2d_ms = 0.0;               // H2D time of pull_for_next issued at this step
  double d2h_ms = 0.0;               // D2H time of write_back issued at end of this step
  double stage_ms = 0.0;             // CPU staging time of stage issued at this step
  double vmm_ms = 0.0;               // per-step workspace delta + Keep::lent VMM time
  double exposed_transfer_ms = 0.0;  // stall before compute starts waiting on this step's pull/stage
  double step_ms = 0.0;              // wall-clock contribution of this step (comp_end - prev_comp_end)
  double comp_start_ms = 0.0;
  double comp_end_ms = 0.0;
  double pull_start_ms = 0.0;
  double pull_end_ms = 0.0;
  double stage_start_ms = 0.0;
  double stage_end_ms = 0.0;
  double wb_end_ms = 0.0;
};

// Priced timeline for the whole walk pass under the exact StepExecutor ring overlap model.
struct PassTiming {
  bool valid = false;
  std::string error;
  double total_ms = 0.0;                   // makespan of the pass (including startup pull/stage and final D2H drain)
  double compute_total_ms = 0.0;           // sum of compute_ms across all steps
  double exposed_transfer_total_ms = 0.0;  // sum of exposed_transfer_ms + trailing D2H drain
  double startup_stall_ms = 0.0;           // time before step 0 compute starts (stage_before_first + pull_before_first)
  double h2d_total_ms = 0.0;               // total H2D busy time (pull_before_first + all pull_for_next)
  double d2h_total_ms = 0.0;               // total D2H busy time (all write_backs)
  double stage_total_ms = 0.0;             // total CPU staging busy time (stage_before_first + all stage)
  double vmm_pass_total_ms = 0.0;          // workspace delta + Keep::lent VMM inside the pass
  double vmm_publish_ms = 0.0;             // one-time resident + streaming-arena map at plan publish (informational)
  double pass_ms = 0.0;                    // prefill pass makespan alone (max(t_gpu, t_copy, t_stage))
  double decode_copy_back_ms = 0.0;        // non-overlappable decode-only weight copy-back before decode step 0
  double kv_reload_ms = 0.0;               // reload of decode-resident kv_exact / recurrent_state after prefill
  double transition_vmm_ms = 0.0;          // prefill<->decode VMM unmap/map/access for non-overlapped + arena granules
  double ttft_ms = 0.0;                    // pass_ms + decode_copy_back_ms + kv_reload_ms + transition_vmm_ms
  uint64_t decode_only_weight_bytes = 0;   // decode-resident weight bytes not kept resident in prefill
  uint64_t tail_overlapped_decode_bytes = 0;  // decode-only weight bytes overlapped via idle VRAM headroom during pass
  uint64_t non_overlappable_pinned_bytes = 0;
  uint64_t non_overlappable_pageable_bytes = 0;
  uint64_t kv_reload_bytes = 0;
  uint64_t stage_bytes_total = 0;          // total bytes copied pageable->pinned during the pass
  std::vector<StepTiming> steps;
};

// Optional decode-phase transition context for pricing non-overlappable decode weight copy-back, KV/ShortConv reload,
// and prefill<->decode VMM transition cost into TTFT (empty = single-phase prefill pass only).
struct DecodeTransitionContext {
  std::span<const uint8_t> decode_resident_in_other_phase;
  uint64_t decode_held_peak_bytes = 0;
  uint64_t held_granule_bytes = 2ull << 20;
};

// Prices a WalkResult under the exact three-timeline ring overlap model of StepExecutor:
//   - CPU staging thread executes stage_before_first and step[s].stage sequentially at stage_bytes_per_ms;
//   - PCIe copy stream executes pull_before_first, step[s].pull_for_next (H2D) and step[s].write_back (D2H) in FIFO
//     order, with end_step(s) fencing copy_stream after compute_done[s] whenever step s writes back or releases arena
//     ranges;
//   - GPU compute stream starts step s at max(prev_comp_end + step_vmm_ms, pull_end[issuer(s)]) where
//     issuer(s) = (s < pull_ahead) ? -1 : (s - pull_ahead).
// When `transition` supplies decode residency, adds non-overlappable decode copy-back, KV reload, and transition VMM
// into `ttft_ms` and `total_ms` (keeping `pass_ms` for the pass makespan alone).
PassTiming price_walk_pass(const interfaces::ResourceManifest& manifest, const WalkPlan& plan,
                           const WalkResult& walk_result, const PrefillStepSpeeds& speeds,
                           const DecodeTransitionContext* transition = nullptr);

// Serializes a HandPlan into the canonical JSON schema accepted by parse_hand_plan_json (tools/plans/*.json).
std::string format_hand_plan_json(const HandPlan& plan, const std::string& description = {});

// True for weight object kinds whose residency/host-tier the solver decides.
bool is_weight_object_kind(interfaces::ObjectKind kind);

// Primary budget bottleneck when solve_prefill_residency fails to find a feasible plan.
enum class ResidencyFailKind : uint8_t { none = 0, vram = 1, pinned = 2, ram = 3, other = 4 };

// Summary of one candidate pass shape evaluated during joint shape + residency search.
struct ShapeCandidateSummary {
  HandPlanShape shape;
  bool feasible = false;
  ResidencyFailKind fail_kind = ResidencyFailKind::none;
  std::string error;
  double total_ms = 0.0;
  double pass_ms = 0.0;
  double decode_copy_back_ms = 0.0;
  double kv_reload_ms = 0.0;
  double transition_vmm_ms = 0.0;
  double compute_ms = 0.0;
  double exposed_transfer_ms = 0.0;
  double vmm_pass_ms = 0.0;
  uint64_t held_vram_bytes = 0;
  uint64_t resident_weight_bytes = 0;
  int resident_weight_objects = 0;
  uint64_t pinned_peak_bytes = 0;
  uint64_t pageable_bytes = 0;
  uint64_t private_host_ram_bytes = 0;
  uint64_t h2d_total_bytes = 0;
  uint64_t d2h_total_bytes = 0;
  uint64_t stage_bytes_total = 0;
  int pull_ahead = 1;
  int stage_ahead = 0;
  int held_row_result_objects = 0;
  int spilled_row_result_objects = 0;
  uint64_t row_result_pinned_peak_bytes = 0;
  size_t walks_evaluated = 0;
  SpeedExtractionStats speed_stats;
};

// Generates the default power-of-2 candidate shapes (pass_rows x sub_rows) from request_rows down to min_rows,
// capping step sub-batch rows (and pass_by_pass pass_rows) at max_sub_rows when max_sub_rows > 0.
std::vector<HandPlanShape> default_candidate_shapes(int request_rows, int min_rows = 512, int max_sub_rows = 0);

using ManifestBuilderFn = std::function<interfaces::ResourceManifest(const HandPlanShape&)>;
using SpeedBuilderFn = std::function<bool(const interfaces::ResourceManifest&, const HandPlanShape&,
                                          PrefillStepSpeeds*, std::string*)>;
using OtherPhaseMaskFn = std::function<std::vector<uint8_t>(const interfaces::ResourceManifest&)>;
using BudgetForShapeFn = std::function<std::optional<PrefillBudgets>(const HandPlanShape&)>;

struct ResidencySolverInput {
  const interfaces::ResourceManifest* manifest = nullptr;
  HandPlanShape shape;
  PrefillBudgets budgets;
  PrefillStepSpeeds speeds;
  // Optional per-object flag (empty = single-phase): 1 if another plan in the session (e.g. decode layout) moves the
  // object off GPU, forcing a host copy even when prefill keeps it resident.
  std::vector<uint8_t> moves_off_device_in_other_phase;
  // Optional per-object flag: 1 if another phase reads the object directly from GPU (Keep::host_read), forcing its
  // host copy (when not resident) onto pinned host memory rather than pageable RAM.
  std::vector<uint8_t> pinned_in_other_phase;
  // Optional per-object flag: 1 if decode keeps the object Keep::resident (weights + visit kv_exact / recurrent_state).
  // Used together with decode_held_peak_bytes to price non-overlappable decode copy-back, KV reload, and transition VMM.
  std::vector<uint8_t> decode_resident_in_other_phase;
  // Optional per-object flag (non-empty when runtime HostSlabs are already allocated at load phase=2):
  // 1 if the object's host slab is pageable, 0 if pinned. When set, the solver respects the exact live host slab
  // tiers (never emitting tier mismatches) and evaluates one exact walk instead of searching host-tier splits.
  std::vector<uint8_t> fixed_host_pageable;
  // Optional per-object flag: 1 if the object is session-permanent resident on GPU with no host copy
  // (session_resident_no_host); solver must always keep it Keep::resident with 0 host backing.
  std::vector<uint8_t> must_be_resident;
  uint64_t decode_held_peak_bytes = 0;
  // Optional joint shape-search callbacks. When build_manifest and build_speeds are set, solve_prefill_residency
  // searches over candidate_shapes (or default_candidate_shapes(shape.rows, min_shape_rows) when empty) jointly with
  // weight residency, host tier, and ring depth.
  ManifestBuilderFn build_manifest;
  SpeedBuilderFn build_speeds;
  OtherPhaseMaskFn build_other_phase_mask;
  OtherPhaseMaskFn build_pinned_in_other_phase_mask;
  OtherPhaseMaskFn build_decode_resident_mask;
  OtherPhaseMaskFn build_fixed_host_pageable_mask;
  OtherPhaseMaskFn build_must_be_resident_mask;
  BudgetForShapeFn budget_for_shape;
  std::vector<HandPlanShape> candidate_shapes;
  int min_shape_rows = 512;
  int max_shape_rows = 0;  // 0 = uncapped (up to shape.rows); >0 caps sub-pass rows (e.g. CUDA kMaxPrefillRows=16384)
  size_t max_seed_walks = 120;  // per-seed walk cap for marginal-gain knapsack (0 = default 120)
  // Candidate ring depths to search. Empty defaults to {1, 2} for pull_ahead and {1, 2} for stage_ahead.
  std::vector<int> candidate_pull_ahead;
  std::vector<int> candidate_stage_ahead;
  // When true (default), per-object row_result hold_between_uses (hold on GPU vs spill to host and re-pull) is a
  // solver decision variable competing for held VRAM alongside resident weights and shape.
  bool optimize_row_result_hold = true;
  // Informational metadata stamped into the emitted HandPlan JSON.
  std::string plan_name = "solved-prefill";
  std::string model_name;
  // Mask passed to WalkOptions::stream_arena_kind_mask (~0u = all kinds).
  uint32_t stream_arena_kind_mask = ~0u;
  // Passed to WalkOptions::include_lent_in_arena (true when backend packs prefill Keep::lent slices into arena).
  bool include_lent_in_arena = false;
  // Passed to WalkOptions::pack_resident_weights_in_pool (true when backend packs resident weights 256B-aligned).
  bool pack_resident_weights_in_pool = false;
  // When false, skips building HandPlan rules / JSON text (UnifiedPlanner consumes walk_plan/walk_result directly).
  bool emit_hand_plan_json = true;
  // Granule size passed to WalkOptions::held_granule_bytes (default 2 MiB CUDA VMM granule).
  uint64_t held_granule_bytes = 2ull << 20;
};

struct ResidencySolverResult {
  bool ok = false;
  ResidencyFailKind fail_kind = ResidencyFailKind::none;
  std::string error;
  std::string search_method;  // "exact_branch_and_bound" or "marginal_gain_knapsack"
  HandPlan hand_plan;
  std::string plan_json;
  WalkPlan walk_plan;
  WalkResult walk_result;
  PassTiming timing;
  uint64_t held_vram_bytes = 0;         // walk_result.arena_peak_bytes
  uint64_t pinned_peak_bytes = 0;       // walk_result.host_peak_bytes
  uint64_t private_host_ram_bytes = 0;  // walk_result.host_peak_bytes + walk_result.private_pageable_bytes
  uint64_t resident_weight_bytes = 0;
  uint64_t streamed_pinned_weight_bytes = 0;
  uint64_t streamed_pageable_weight_bytes = 0;
  int resident_weight_objects = 0;
  int streamed_pinned_weight_objects = 0;
  int streamed_pageable_weight_objects = 0;
  int held_row_result_objects = 0;
  int spilled_row_result_objects = 0;
  uint64_t row_result_pinned_peak_bytes = 0;
  size_t walks_evaluated = 0;
  SpeedExtractionStats speed_stats;
  std::vector<ShapeCandidateSummary> evaluated_shapes;
};

// Solves per-weight-object residency (resident vs streamed), host tier (pinned vs pageable), and ring depth
// (pull_ahead, stage_ahead) for the fastest prefill pass that fits all three real budgets.
ResidencySolverResult solve_prefill_residency(const ResidencySolverInput& input);

}  // namespace flyx::plan
