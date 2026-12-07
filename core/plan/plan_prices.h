// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Plan prices (2D offload, Section 5 Fifth Revision): compile every feasible
// merged candidate's lowered program once per baked state, and price every
// candidate at the unit's exact SplitInput with zero allocation and pruning
// against the incumbent. Retires the 2-D cell-bisection table (PlanTable,
// survivors, K, cell, global edges, noise-width closure).
//
// Build (per baked state, background, debounced, atomic swap):
// 1. Enumerate via CandidateSource; merge equivalent candidates over the domain
//    (keeping earliest canonical ID for ties).
// 2. Intern each bare program once preserving layer order; layers of the same
//    execution signature share leaf handles while keeping layer-specific state.
// 3. For each merged candidate and full width w, compile full-width runs into
//    either Certified Affine Pieces (proved affine primitives + fixed event set
//    and resource edges + single source-to-sink witness path attaining makespan
//    at both ends) or Residue Prefix Sums P_w(p + w) = P_w(p) + F(p, w).
//    Layer-major groups and cross-pass coupled programs are priced as groups.
// 4. Irregular tails evaluate the pre-bound program at (p, u); u = 1 and whole-
//    unit decode widths <= FLYX_MAX_ROWS compile as hot scalar profiles.
// 5. Declare per-segment tail coverage (width_independent_law,
//    cross_width_bound, or refusal naming scope).
// 6. Precompute M_out, M_back, and uncached graph capture cost once.
//
// Pure plain data in and out: no backend calls, no clocks.
#pragma once

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "core/plan/baked_state.h"
#include "core/plan/candidate_source.h"
#include "core/plan/choose.h"
#include "core/plan/memory_table.h"
#include "core/plan/move_cost.h"
#include "core/plan/offload_plan.h"
#include "core/plan/pass_pricer.h"
#include "core/plan/price.h"
#include "core/plan/split_passes.h"
#include "core/plan/stage_schedule.h"
#include "core/plan/time_source.h"
#include "core/plan/work_key.h"
#include "flyx/backend_abi.h"

namespace flyx::plan {

// Exact refusal reason on pick_offload_plan (unchanged from prior revisions:
// never clamped, never silently falls back). Section 14 enum name: NoPlanReason.
enum class NoPlanReason {
  none,
  no_table,  // PlanPrices invalid/missing or no priceable candidate in domain
  wrong_batch_kind,
  rows_out_of_range,
  context_out_of_range,
  launch_too_wide,  // fused_decode launch wider than FLYX_MAX_ROWS or wider than any candidate
};

const char* no_plan_reason_name(NoPlanReason reason) noexcept;

// Whether the picked plan is a certified minimum over ALL feasible candidates
// or the cheapest priceable plan (when at least one feasible candidate was
// unpriceable at this unit). Section 5 Lookup Step 3.
enum class OptimalityStatus {
  none,
  certified_minimum,
  cheapest_priceable,
};

const char* optimality_status_name(OptimalityStatus status) noexcept;

// Which compiled run representation a (program, width) profile uses.
enum class RunForm {
  certified_affine,
  residue_prefix,
  direct_schedule,
};

const char* run_form_name(RunForm form) noexcept;

// Declared tail coverage rule per reachable width segment (Section 5 Build Step 5).
enum class TailCoverageKind {
  width_independent_law,
  cross_width_bound,
  refusal,
};

const char* tail_coverage_kind_name(TailCoverageKind kind) noexcept;

struct SegmentTailCoverage {
  int u_lo = 1;
  int u_hi = 1;
  TailCoverageKind kind = TailCoverageKind::refusal;
  std::string scope;
  bool operator==(const SegmentTailCoverage&) const = default;
};

// Two-way fork-join statistics (Section 5 Score): tracks n, sum(X), sum(Y),
// sum(Z^2), sum(|Z|) and which branch finished last with Z = X - Y from the
// same fork so bias E[max(X,Y)] - max(EX,EY) = (E|Z| - |EZ|)/2 can be compared
// against the winner/runner-up margin.
struct JoinStats {
  std::string join_id;
  int64_t n = 0;
  double sum_x = 0.0;
  double sum_y = 0.0;
  double sum_z2 = 0.0;
  double sum_abs_z = 0.0;
  std::string last_branch;  // "x", "y", or "tie"

  void record(double x, double y) {
    const double z = x - y;
    ++n;
    sum_x += x;
    sum_y += y;
    sum_z2 += z * z;
    sum_abs_z += std::fabs(z);
    if (z > 1e-12) {
      last_branch = "x";
    } else if (z < -1e-12) {
      last_branch = "y";
    } else {
      last_branch = "tie";
    }
  }

  double bias_ms() const {
    if (n <= 0) return 0.0;
    const double ez = (sum_x - sum_y) / double(n);
    const double e_abs_z = sum_abs_z / double(n);
    return 0.5 * std::max(0.0, e_abs_z - std::fabs(ez));
  }

  bool operator==(const JoinStats&) const = default;
};

// One certified piece on [p_lo, p_hi] (inclusive integer pass start contexts):
// - If `on_demand` is false and `ok` is true: F(p, w) = slope * p + intercept,
//   noise(p, w) = noise_slope * p + noise_intercept is mathematically proved
//   exact for every integer p in [p_lo, p_hi], witnessed by `witness_nodes`.
// - If `on_demand` is true: narrow straddling/non-affine slice inside a wide
//   context domain; evaluated exactly at lookup via pre-bound program.
// - If `ok` is false: unpriceable interval (names missing scope).
struct CertifiedAffinePiece {
  int p_lo = 0;
  int p_hi = 0;
  bool ok = false;
  bool proven = false;
  bool on_demand = false;
  double slope = 0.0;
  double intercept = 0.0;
  double noise_slope = 0.0;
  double noise_intercept = 0.0;
  double min_ms = 0.0;
  std::vector<int> witness_nodes;
  int exposed_transfers = 0;
  int hidden_transfers = 0;
  std::string missing;

  double eval_ms(int p) const noexcept { return slope * double(p) + intercept; }
  double eval_noise(int p) const noexcept { return std::max(0.0, noise_slope * double(p) + noise_intercept); }
  bool operator==(const CertifiedAffinePiece&) const = default;
};

// Exact residue prefix sum table: P_w(p + w) = P_w(p) + F(p, w) initialized on
// each residue class mod w. Exact for any deterministic scalar pass price;
// a full-width run costs two array reads.
struct ResiduePrefixTable {
  int width = 0;
  int max_p = -1;
  std::vector<double> prefix_ms;
  std::vector<double> prefix_noise;
  std::vector<int> prefix_unpriceable;  // cumulative unpriceable or unproven pass count per residue chain
  double min_pass_ms = 0.0;
  bool has_any_unpriceable = false;
  bool all_unpriceable = false;

  bool empty() const noexcept { return width <= 0 || max_p < 0 || (!all_unpriceable && prefix_ms.empty()); }
  size_t memory_bytes() const noexcept {
    return prefix_ms.capacity() * sizeof(double) + prefix_noise.capacity() * sizeof(double) +
           prefix_unpriceable.capacity() * sizeof(int);
  }
  bool operator==(const ResiduePrefixTable&) const = default;
};

// Sound per-device resource floor prefix table for coupled (e.g. layer_by_layer)
// multi-pass widths: sums non-once stage solo durations along each residue class
// mod w so dominated candidates prune in O(1) without running full-group DAGs.
struct CoupledFloorPrefix {
  int width = 0;
  int max_p = -1;
  bool valid = false;
  bool all_unpriceable = false;
  bool has_any_unpriceable = false;
  uint8_t active_dev_mask = 0;
  std::array<std::vector<double>, 6> dev_prefix_ms;
  std::vector<int> prefix_unpriceable;

  bool empty() const noexcept { return !valid || width <= 0 || max_p < 0; }
  size_t memory_bytes() const noexcept {
    size_t b = prefix_unpriceable.capacity() * sizeof(int);
    for (const auto& v : dev_prefix_ms) b += v.capacity() * sizeof(double);
    return b;
  }
  bool operator==(const CoupledFloorPrefix&) const = default;
};

// Compiled scalar / run-sum profile for one (program, width) pair.
struct CompiledWidthProfile {
  int width = 0;
  int max_p = -1;
  RunForm form = RunForm::direct_schedule;
  std::vector<CertifiedAffinePiece> pieces;
  ResiduePrefixTable prefix;
  CoupledFloorPrefix coupled_floor;
  double min_pass_ms = 0.0;
  bool has_any_unpriceable = false;
  bool is_coupled = false;
  bool valid = false;

  size_t memory_bytes() const noexcept {
    size_t b = pieces.capacity() * sizeof(CertifiedAffinePiece) + prefix.memory_bytes() +
               coupled_floor.memory_bytes();
    for (const auto& pc : pieces) {
      b += pc.witness_nodes.capacity() * sizeof(int) + pc.missing.capacity();
    }
    return b;
  }
  bool operator==(const CompiledWidthProfile&) const = default;
};

// Shared execution-signature class for layers within an interned program
// (Section 5 Build Step 2): e.g. Qwen4 GDN vs attention, Inkling window vs full.
struct ExecutionSignatureClass {
  int class_id = 0;
  int representative_layer = 0;
  int layer_count = 0;
  std::string summary;
  std::vector<std::string> leaf_scopes;  // bound series/transfer scopes for trace
  bool operator==(const ExecutionSignatureClass&) const = default;
};

// Interned bare program preserving layer order while sharing execution-signature
// leaf handles across identical layer classes (Section 5 Build Step 2).
struct InternedProgram {
  int program_id = 0;
  bool is_fenced_scalar = false;
  bool rows_per_pass_independent = false;
  int single_pass_equiv_prog_id = -1;
  std::vector<int> layer_signature_class;  // per layer, preserving layer order
  std::vector<ExecutionSignatureClass> classes;
  std::vector<SegmentTailCoverage> tail_coverage;
  // Hot scalar profiles for u = 1 and each whole-unit decode width <= FLYX_MAX_ROWS.
  std::array<CompiledWidthProfile, FLYX_MAX_ROWS + 1> hot_decode_profiles;
  // Compiled full-width profiles keyed by width w (sorted by width).
  std::vector<CompiledWidthProfile> width_profiles;

  const CompiledWidthProfile* find_width_profile(int w) const noexcept {
    if (w >= 1 && w <= FLYX_MAX_ROWS && hot_decode_profiles[size_t(w)].valid) {
      return &hot_decode_profiles[size_t(w)];
    }
    for (const auto& wp : width_profiles) {
      if (wp.width == w && wp.valid) return &wp;
    }
    return nullptr;
  }

  size_t memory_bytes() const noexcept {
    size_t b = layer_signature_class.capacity() * sizeof(int) +
               classes.capacity() * sizeof(ExecutionSignatureClass) +
               tail_coverage.capacity() * sizeof(SegmentTailCoverage) +
               width_profiles.capacity() * sizeof(CompiledWidthProfile);
    for (const auto& c : classes) {
      b += c.summary.capacity() + c.leaf_scopes.capacity() * sizeof(std::string);
      for (const auto& s : c.leaf_scopes) b += s.capacity();
    }
    for (const auto& tc : tail_coverage) b += tc.scope.capacity();
    for (const auto& hp : hot_decode_profiles) b += hp.memory_bytes();
    for (const auto& wp : width_profiles) b += wp.memory_bytes();
    return b;
  }
};

// One merged candidate in canonical order (Section 5 Build Step 1).
struct MergedCandidate {
  OffloadPlan plan;
  int canonical_index = 0;
  std::vector<int> merged_from_indices;
  int program_id = 0;
  int effective_w = 0;
  bool has_cached_graph = false;
  PrecomputedMove move;
  double move_total_ms = 0.0;
  double move_noise_ms = 0.0;
  std::vector<interfaces::LayerPlacementInput> layer_inputs;
  std::string placement_id;

  size_t memory_bytes() const noexcept {
    size_t b = merged_from_indices.capacity() * sizeof(int) +
               layer_inputs.capacity() * sizeof(interfaces::LayerPlacementInput) + placement_id.capacity();
    for (const auto& li : layer_inputs) {
      b += li.gpu_experts.capacity() * sizeof(int) + li.cold_expert_indices.capacity() * sizeof(int);
    }
    return b;
  }
};

// Lookup result returned by pick_offload_plan. plan == nullptr iff
// no_plan != NoPlanReason::none. Exposes L2 quotes directly for L4 apply/return.
struct PickedPlan {
  const OffloadPlan* plan = nullptr;
  NoPlanReason no_plan = NoPlanReason::none;
  OptimalityStatus optimality = OptimalityStatus::none;
  const QuoteRef* outward_quote = nullptr;
  const QuoteRef* return_quote = nullptr;
  const QuoteRequest* return_quote_request = nullptr;
  const OffloadPlan* return_plan = nullptr;
  uint64_t return_fence_bytes = 0;
  bool operator==(const PickedPlan&) const = default;
};

// Caller-owned scratch buffer for zero-allocation lookup and trace inspection.
// Call prices.init_scratch(scratch) before steady-state lookups.
struct PickScratch {
  struct EvaluatedCandidate {
    const OffloadPlan* plan = nullptr;
    int candidate_index = -1;
    int merged_index = -1;
    double total_ms = 0.0;
    double move_out_ms = 0.0;
    double pass_ms = 0.0;
    double move_back_ms = 0.0;
    double noise_ms = 0.0;
    double lower_bound_ms = 0.0;
    bool ok = false;
    bool pruned = false;
    bool feasible_unpriced = false;
    bool sampled = false;
    int exposed_transfers = 0;
    int hidden_transfers = 0;
    std::string missing;
    bool operator==(const EvaluatedCandidate&) const = default;
  };
  struct CachedSplit {
    int plan_width = 0;
    CompressedSplit split;
  };

  std::vector<EvaluatedCandidate> evaluated;
  std::vector<PricedCandidate> priced_candidates;
  std::vector<CachedSplit> split_cache;
  size_t split_cache_used = 0;
  CompressedSplit winner_split;
  PassList passes;
  std::vector<PassShape> fused_passes;
  std::string tmp_missing;
  PassPricerScratch pricing;
  std::vector<JoinStats> winner_joins;

  int steps_taken = 0;
  int op_count = 0;
  int pruned_count = 0;
  int picked_candidate_index = -1;
  int picked_merged_index = -1;
  int fused_moves_pruned_by_bound = 0;
  OptimalityStatus optimality = OptimalityStatus::none;
  double picked_total_ms = 0.0;
  double picked_move_out_ms = 0.0;
  double picked_pass_ms = 0.0;
  double picked_move_back_ms = 0.0;
  double picked_noise_ms = 0.0;
  int winner_exposed_transfers = 0;
  int winner_hidden_transfers = 0;
  bool picked_sampled = false;

  void reserve(size_t max_candidates, size_t max_distinct_widths = 16, size_t max_passes = 32, size_t n_layers = 1,
               size_t max_experts = 0, size_t max_stages_per_layer = 16, size_t max_slots = 1,
               size_t max_work_passes = 1, size_t max_cpu_stages = 0, size_t min_ram_intervals = 0) {
    evaluated.reserve(std::max<size_t>(1, max_candidates));
    priced_candidates.reserve(std::max<size_t>(1, max_candidates));
    const size_t n_sc = std::max<size_t>(1, max_distinct_widths);
    if (split_cache.size() < n_sc) split_cache.resize(n_sc);
    for (auto& cs : split_cache) cs.split.runs.reserve(std::max<size_t>(4, max_passes));
    winner_split.runs.reserve(std::max<size_t>(4, max_passes));
    passes.passes.reserve(std::max<size_t>(1, max_passes));
    if (fused_passes.empty()) fused_passes.resize(1);
    tmp_missing.reserve(256);
    winner_joins.reserve(16);
    pricing.reserve(max_work_passes, n_layers, max_experts, max_stages_per_layer, max_slots, max_cpu_stages,
                    min_ram_intervals);
    // PassPricerScratch::reserve caps per_pass_work/schedule at kMaxWindowPasses (16);
    // extend capacity for direct multi-pass whole-group launches up to max_work_passes.
    if (max_work_passes > PassPricerScratch::kMaxWindowPasses) {
      const size_t nl = std::max<size_t>(1, n_layers);
      const size_t ms = std::max<size_t>(4, max_stages_per_layer);
      if (pricing.per_pass_work.size() < max_work_passes) {
        pricing.per_pass_work.resize(max_work_passes);
      }
      for (auto& pv : pricing.per_pass_work) {
        if (pv.size() < nl) pv.resize(nl);
        for (auto& lw : pv) {
          lw.stages.reserve(ms);
          lw.rows_per_expert.reserve(max_experts);
        }
      }
      pricing.chunks.reserve(max_work_passes);
      const size_t total_stages = max_work_passes * nl * ms;
      pricing.stage_pool.reserve(total_stages);
      while (pricing.stage_pool.size() < total_stages) {
        interfaces::WorkStage ws;
        ws.stage_id.reserve(31);
        ws.kernel.reserve(31);
        ws.depends_on.reserve(4);
        pricing.stage_pool.push_back(std::move(ws));
      }
      pricing.schedule.reserve(total_stages, total_stages * 4, std::max<size_t>(1, max_slots), min_ram_intervals);
    }
  }

  size_t allocated_bytes() const {
    size_t b = evaluated.capacity() * sizeof(EvaluatedCandidate) +
               priced_candidates.capacity() * sizeof(PricedCandidate) +
               split_cache.capacity() * sizeof(CachedSplit) +
               winner_split.runs.capacity() * sizeof(SplitRun) +
               passes.passes.capacity() * sizeof(PassShape) +
               fused_passes.capacity() * sizeof(PassShape) +
               tmp_missing.capacity() +
               winner_joins.capacity() * sizeof(JoinStats) + pricing.allocated_bytes();
    for (const auto& ev : evaluated) b += ev.missing.capacity();
    for (const auto& cs : split_cache) b += cs.split.runs.capacity() * sizeof(SplitRun);
    return b;
  }
};

// Build domain:
// - single: (context_length c, rows r) with 1 <= r <= rows_max and c + r <= ctx_max
// - fused_decode: 1 <= R <= min(rows_max, FLYX_MAX_ROWS) and each request has
//   req.context_length + req.rows <= ctx_max.
struct PlanDomain {
  BatchKind kind = BatchKind::single;
  int rows_max = 1;
  int ctx_max = 0;
  bool collect_trace = false;
  bool fused_stay_only_at_most_3_cold_paths = false;  // explicit eligibility rule (Section 5 Lookup Step 4)
  bool plain_mode = false;  // Section 5 "Run first" Plain seam: replay passes (<=16 1-by-1, >16 sampled), no compilation/pruning
  bool operator==(const PlanDomain&) const = default;
};

// Which implementation built PlanPrices for every Section 13 seam.
struct PlanSeamNames {
  const char* work_key = "";
  const char* candidate_source = "";
  const char* layer_inputs = "";
  const char* split_passes = "";
  const char* pricer = "";
  const char* time_source = "";
  const char* expert_touch = "";
  const char* move_cost = "";
  const char* choose = "";
  const char* prices = "";
  bool operator==(const PlanSeamNames&) const = default;
};

// One series the build read, with the measured points behind every bound.
struct SeriesTrace {
  std::string scope;
  std::string axis;
  struct Point {
    double work = 0;
    double min_ms = 0;
    double max_ms = 0;
    int sample_count = 0;
    bool operator==(const Point&) const = default;
  };
  std::vector<Point> points;
  bool operator==(const SeriesTrace&) const = default;
};

// Every priced stage value behind the build, deduped by (scope, basis).
struct ValueBasis {
  std::string scope;
  std::string basis;
  bool operator==(const ValueBasis&) const = default;
};

// Precomputed fused_decode candidate materialized at exact launch width R.
struct FusedCandidateEntry {
  OffloadPlan plan;
  int source_candidate_index = 0;
  std::string placement_id;
  PrecomputedMove move;
};

// Immutable Section 5 R5 build product replacing PlanTable.
struct PlanPrices {
  static constexpr size_t kMaxLookupRamIntervals = ScheduleScratch::kMaxLookupRamIntervals;

  static const char* implementation_name();

  PlanPrices() = default;
  PlanPrices(const PlanPrices& o);
  PlanPrices& operator=(const PlanPrices& o);
  PlanPrices(PlanPrices&& o) noexcept;
  PlanPrices& operator=(PlanPrices&& o) noexcept;
  ~PlanPrices() = default;

  static std::optional<PlanPrices> build(const PlanDomain& domain, const std::vector<OffloadPlan>& plans,
                                         const PassPricer& pricer, const MoveCost& moves,
                                         int (*chooser)(std::span<const PricedCandidate>) = choose,
                                         std::string* missing = nullptr, const std::string& reason = "",
                                         const char* chooser_name = nullptr,
                                         std::span<const LayerResidency> start_residency = {},
                                         std::span<const LayerResidency> end_residency = {});
  static std::optional<PlanPrices> build(const PlanDomain& domain, const std::vector<QuotedCandidate>& quoted,
                                         const PassPricer& pricer, const MoveCost& moves,
                                         int (*chooser)(std::span<const PricedCandidate>) = choose,
                                         std::string* missing = nullptr, const std::string& reason = "",
                                         const char* chooser_name = nullptr,
                                         std::span<const LayerResidency> start_residency = {},
                                         std::span<const LayerResidency> end_residency = {});
  static std::optional<PlanPrices> build(const PlanDomain& domain, const MemoryTable& memory_table,
                                         const PassPricer& pricer, const MoveCost& moves,
                                         int (*chooser)(std::span<const PricedCandidate>) = choose,
                                         std::string* missing = nullptr, const std::string& reason = "",
                                         const char* chooser_name = nullptr,
                                         std::span<const LayerResidency> start_residency = {},
                                         std::span<const LayerResidency> end_residency = {});

  void init_scratch(PickScratch& scratch) const {
    scratch.reserve(std::max(merged_candidates.size(), candidates.size()), distinct_widths.size(),
                    scratch_max_passes, scratch_n_layers, scratch_max_experts, scratch_max_stages_per_layer,
                    scratch_max_slots, scratch_max_work_passes, scratch_max_cpu_stages, required_ram_interval_cap);
  }

  size_t memory_bytes() const noexcept;

  bool valid = false;
  PlanDomain domain;
  BakedState baked;
  PlanSeamNames seams;
  std::string reason;
  uint64_t build_epoch = 0;

  // Step 1: raw and merged candidates.
  std::vector<QuotedCandidate> candidates;
  bool has_quoted_candidates = false;
  std::vector<MergedCandidate> merged_candidates;
  std::vector<int> distinct_widths;

  // Step 2 & 3 & 4 & 5: interned bare programs with compiled run profiles,
  // hot decode scalar profiles, and declared tail coverage rules.
  std::vector<InternedProgram> programs;

  // Fused-decode candidate lists indexed by launch rows R in 1..FLYX_MAX_ROWS.
  std::array<std::vector<FusedCandidateEntry>, FLYX_MAX_ROWS + 1> fused_stay_by_rows;
  std::array<std::vector<FusedCandidateEntry>, FLYX_MAX_ROWS + 1> fused_move_by_rows;
  std::vector<std::vector<interfaces::LayerPlacementInput>> raw_layer_inputs;

  // Trace telemetry (populated when domain.collect_trace is true).
  std::vector<SeriesTrace> series;
  std::vector<ValueBasis> value_bases;

  // Scratch sizing hints for zero-alloc lookup.
  size_t scratch_max_passes = 16;
  size_t scratch_max_work_passes = 1;
  size_t scratch_n_layers = 1;
  size_t scratch_max_experts = 0;
  size_t scratch_max_stages_per_layer = 16;
  size_t scratch_max_slots = 1;
  size_t scratch_max_cpu_stages = 0;
  size_t required_ram_interval_cap = 32;

  // Owned lookup pricer/moves/chooser (rebound to `this->baked` on copy/move).
  std::optional<PassPricer> lookup_pricer;
  std::optional<MoveCost> lookup_moves;
  int (*lookup_chooser)(std::span<const PricedCandidate>) = choose;
};

// Exact Section 5 R5 lookup:
// - Validates key against domain and batch kind (zero clamping, zero fallback).
// - Splits once per distinct splitting policy via split_passes_compressed_into.
// - Scans merged candidates in canonical order, pruning by sound lower bound,
//   using hot scalar profiles for decode widths, certified affine / residue
//   prefix sums for full-width runs, pre-bound program evaluation for irregular
//   tails, and exact group scheduling for layer_by_layer / coupled programs.
// - Zero allocation when `scratch` was initialized with `prices.init_scratch`.
PickedPlan pick_offload_plan(const PlanPrices& prices, const WorkKey& key, const SplitInput& split_input,
                             PickScratch& scratch);

// Convenience overload using SplitInput{prices.baked.split_rules} (no cuts).
inline PickedPlan pick_offload_plan(const PlanPrices& prices, const WorkKey& key, PickScratch& scratch) {
  SplitInput input;
  input.rules = prices.baked.split_rules;
  return pick_offload_plan(prices, key, input, scratch);
}

}  // namespace flyx::plan
