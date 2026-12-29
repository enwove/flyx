// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Prefill residency solver over a model's resource manifest and walk (core/plan/resource_walk.h).
//
// Given a manifest, real memory budgets (held VRAM, pinned host RAM, available private host RAM), measured speeds
// (per-step GPU compute time, measured pinned PCIe H2D/D2H rates, measured CPU pageable->pinned
// staging rate, optional VMM cost model), and which objects another session phase (e.g. decode layout) moves off the
// GPU, solves per weight object:
//   - resident for the pass vs streamed;
//   - for streamed weights: pinned vs pageable host home;
//   - ring depth (pull_ahead, stage_ahead).
//
// Constraints (walk formulas):
//   held_vram_bytes        = walk.arena_peak_bytes <= budgets.device_bytes
//   pinned_peak_bytes      = walk.host_peak_bytes  <= budgets.pinned_bytes
//   private_host_ram_bytes = walk.host_peak_bytes + walk.pageable_bytes <= budgets.ram_bytes
//
// Objective: minimum priced prefill pass makespan under a model of StepExecutor's ring: the CPU staging thread and
// the PCIe copy stream (H2D pulls, D2H write-backs) as FIFO lanes issued at their nominal begin_step / end_step
// points and sharing an optional host DDR cap, the GPU compute stream, plus per-step VMM. The model is priced, not
// replayed: in-place host reads, mapped reads, and executor lookahead stay outside it. Ties break deterministically
// on total transferred + staged bytes and private host RAM.
//
// Pure C++ in core/plan: knows no model family, layer kind special cases, or backend internals.
#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "core/interfaces/resource_manifest.h"
#include "core/plan/candidate_shapes.h"
#include "core/plan/deeper_depth.h"
#include "core/plan/hand_plan.h"
#include "core/plan/hand_plan_export.h"
#include "core/plan/manifest_objects.h"
#include "core/plan/move_in.h"
#include "core/plan/pass_timing.h"
#include "core/plan/resource_walk.h"

namespace flyx::plan {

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
  double move_in_ms = 0.0;  // the winner's move from the bound layout (included in total_ms when priced)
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
  bool budget_exhausted = false;  // this shape's search stopped early on ResidencySolverInput::max_walks
};

using ManifestBuilderFn = std::function<interfaces::ResourceManifest(const HandPlanShape&)>;
using SpeedBuilderFn = std::function<bool(const interfaces::ResourceManifest&, const HandPlanShape&,
                                          PrefillStepSpeeds*, std::string*)>;
using OtherPhaseMaskFn = std::function<std::vector<uint8_t>(const interfaces::ResourceManifest&)>;
using BudgetForShapeFn = std::function<std::optional<PrefillBudgets>(const HandPlanShape&)>;

class PrefillPricing;  // core/plan/prefill_pricing.h
struct PrefillQuote;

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
  // Optional per-object code for where the object's valid copy starts this pass (empty = unknown, every object alike):
  // 0 = no valid device copy, 1 = a valid device copy is already resident (RuntimeStateSnapshot::active_weights);
  // Other codes are kMoveIn* constants. Only price_move_in enables the migration term.
  std::vector<uint8_t> move_in_source;
  // Charge the initial copy and retirement once, including residents absent from the manifest.
  bool price_move_in = false;
  // Residents of the source the manifest does not name, retired by every candidate of it (count_move_in's `outside`).
  MoveInCost move_in_outside;
  // Every non-empty per-object vector above must hold one entry per manifest object; the solve fails otherwise.
  bool single_copy_experts = false;  // keep the load's ownership when a pass promotes a group
  uint64_t decode_held_peak_bytes = 0;
  // Optional joint shape-search callbacks. When build_manifest and build_speeds are set, solve_prefill_residency
  // searches over candidate_shapes (or default_candidate_shapes(shape.rows, min_shape_rows) when empty) jointly with
  // weight residency, host tier, and ring depth.
  ManifestBuilderFn build_manifest;
  // The planner already owns a per-shape manifest. Standalone builders can still return a value.
  std::function<std::shared_ptr<const interfaces::ResourceManifest>(const HandPlanShape&)> shared_manifest;
  SpeedBuilderFn build_speeds;
  OtherPhaseMaskFn build_other_phase_mask;
  OtherPhaseMaskFn build_pinned_in_other_phase_mask;
  OtherPhaseMaskFn build_decode_resident_mask;
  OtherPhaseMaskFn build_fixed_host_pageable_mask;
  OtherPhaseMaskFn build_must_be_resident_mask;
  OtherPhaseMaskFn build_move_in_source_mask;
  std::function<MoveInCost(const interfaces::ResourceManifest&)> build_move_in_outside;
  BudgetForShapeFn budget_for_shape;
  std::vector<HandPlanShape> candidate_shapes;
  int min_shape_rows = 512;
  int max_shape_rows = 0;  // 0 = uncapped (up to shape.rows); >0 caps sub-pass rows (e.g. CUDA kMaxPrefillRows=16384)
  // Explicit diagnostic solves may certify an indivisible, coupled domain of at most 12 decisions.
  // Automatic requests disable certification, including on small models.
  bool certify_small_domain = true;
  // Shared cap on real source and pass walks. Zero means unlimited. Reused walks count once.
  // A refused walk sets budget_exhausted and clears exact. Only complete quotes can win.
  size_t max_walks = 0;
  // Candidate ring depths to search. Empty defaults to {1, 2} for pull_ahead and {1, 2} for stage_ahead.
  // Pull candidates outside [1, U] (U: the minimum over the source manifest and every actual pass of
  // max(1, steps)) are dropped, an explicit list with none legal refuses the shape, and duplicates are searched
  // once (first-seen order). Stage candidates follow per pull: 0 reads as that pull depth, duplicates of the
  // effective depth are searched once, negative depths are dropped, and an explicit list of nothing else refuses.
  // Every normalized (pull, stage) pair is searched: a winner staging nothing at one stage never skips another.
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
  // Passed to WalkOptions::stage_ring_floor_bytes: the pinned stage ring the passes before this one used.
  uint64_t stage_ring_floor_bytes = 0;
  // Passed to WalkOptions::pack_resident_weights_in_pool (true when backend packs resident weights 256B-aligned).
  bool pack_resident_weights_in_pool = false;
  // When false, skips building HandPlan rules / JSON text (UnifiedPlanner consumes walk_plan/walk_result directly).
  bool emit_hand_plan_json = true;
  // Granule size passed to WalkOptions::held_granule_bytes (default 2 MiB CUDA VMM granule).
  uint64_t held_granule_bytes = 2ull << 20;
  // Optional: the work's passes under one solved shape (prefill_pricing.h), asked once per solved shape (input.shape
  // and *manifest, or each candidate shape of a joint search with the manifest built for it). The manifest is lent
  // for that shape's solve only: the pricing may alias it (a one-pass split whose pass manifest is that object reuses
  // the candidate's walk) and is dropped when the shape's solve ends. Unset: every candidate is its one walk over the
  // manifest against `budgets` (the standalone and CLI path, unchanged). Set: nullptr, a throw or a pricing that is not
  // ok() refuses the shape (fail_kind other); nothing falls back to the one-walk rule. Every candidate is then walked
  // under pricing.walk_options() (the bind's contract) and quoted over every pass before anything compares it:
  //   - candidates, ring depths and shapes compare by better_keys on the quote's keys (the move-in and the return home
  //     once each); feasibility is the quote's (each pass inside its own shape's budgets), and under max_walks every
  //     pass walk charges the one shared budget at its call site;
  //   - repairs and refusals read the quote: each budget's fit over every pass, the largest pass's peaks, the worst
  //     pass's shortfall and the tightest pass's device room; `budgets` is not read;
  //   - the device prune is a pass's (resident bytes plus that pass's largest step workspace over its device budget,
  //     on passes that hold every searched weight at its bytes), so `exact` keeps its meaning over every pass.
  // Each candidate costs its walk plus one projection, walk and price per pass (a one-pass split reusing its walk);
  // walks_evaluated counts them all, including the verification of the computed mask.
  std::function<std::shared_ptr<const PrefillPricing>(const HandPlanShape&, const interfaces::ResourceManifest&)>
      build_prefill_pricing;
};

struct ResidencySolverResult {
  bool ok = false;
  ResidencyFailKind fail_kind = ResidencyFailKind::none;
  std::string error;
  // "analytical" for a direct allocation, "exact_subsets" for a small discrete certificate.
  std::string search_method;
  // Only complete small-domain certification can prove optimality (or infeasibility) across
  // the requested shapes, depths, weight subsets and row holds. Host placement and ownership
  // follow their fixed policies. A refused quote or truncated traversal cannot supply a proof.
  bool exact = false;
  // True when max_walks stopped this solve before its search had evaluated everything it would otherwise evaluate
  // (a walk at the cap was refused).  walks_evaluated then holds the walks actually made (never more than
  // max_walks), a complete feasible winner found before the stop is still returned, and a failure reports only
  // that none was found, never that none fits.  False for an unlimited solve, and when the final candidate exactly
  // spends the budget with the traversal otherwise complete.
  bool budget_exhausted = false;
  HandPlan hand_plan;
  std::string plan_json;
  WalkPlan walk_plan;
  WalkResult walk_result;
  PassTiming timing;
  uint64_t held_vram_bytes = 0;         // walk_result.arena_peak_bytes
  uint64_t pinned_peak_bytes = 0;       // walk_result.host_peak_bytes
  uint64_t private_host_ram_bytes = 0;  // walk_result.host_peak_bytes + walk_result.private_pageable_bytes
  uint64_t resident_weight_bytes = 0;
  uint64_t streamed_pageable_weight_bytes = 0;
  int resident_weight_objects = 0;
  int held_row_result_objects = 0;
  int spilled_row_result_objects = 0;
  uint64_t row_result_pinned_peak_bytes = 0;
  size_t walks_evaluated = 0;
  std::vector<ShapeCandidateSummary> evaluated_shapes;
  // With build_prefill_pricing: the winner's quote over the work's passes, its `first` cleared (no manifest, projection
  // or walk: the caller binds walk_plan, its source decisions, over each pass). walk_plan and walk_result stay the
  // candidate's own decisions and walk over the solved manifest (what an allocator projects from, never the first
  // pass's projection). timing carries the quote's totals (total_ms = keys.total_ms with move_in once, pass_ms, compute,
  // exposed, in-pass VMM, the return home, ttft, stage bytes; no per-step timeline or lane times: each pass's price is
  // in passes), and held_vram_bytes, pinned_peak_bytes and private_host_ram_bytes are its largest pass's.
  // row_result_pinned_peak_bytes stays walk_result's. Null without a pricing, or when the solve failed.
  std::shared_ptr<const PrefillQuote> prefill_quote;
};

// Solves per-weight-object residency (resident vs streamed), host tier (pinned vs pageable), and ring depth
// (pull_ahead, stage_ahead). An accepted plan fits all three budgets in every actual pass.
ResidencySolverResult solve_prefill_residency(const ResidencySolverInput& input);

}  // namespace flyx::plan
