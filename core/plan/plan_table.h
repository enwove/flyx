// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Plan table (2D offload): build once over the single-request domain in the
// background, look up per unit with zero allocation and bounded steps.
// Section 5 of docs/design/offload-plan.md (Design Revision 4):
// - single: starts from ONE cell covering the whole domain (no global edges).
//   Each candidate keeps its own monotone pieces (from split_passes, layer_work,
//   and measured breakpoints of the series it reads). Piece-by-piece priceability,
//   noise-width survivor pruning (best_high - low_c <= noise(best_high)), and
//   per-cell K(cell) = max(1, floor(0.01 * min_possible_price(cell) / t_price(cell)))
//   read from the startup t_price rows ladder; larger-span bisection down to 1x1.
// - fused_decode: NO table and NO (R, A) key. Priced exactly at lookup from
//   the launch's real geometry (std::span<const RequestShape>, zero-alloc into
//   PickScratch): stay candidates keeping R0 with width == launch rows (at most
//   the 3 cold paths), plus any move candidate whose round-trip move cost alone
//   is strictly below the best stay price (checked by physical bound, never
//   assumed).
// Explicit NoPlanReason refusal on domain/kind mismatch: zero clamping, zero
// fallback. Section 13 seam: cells_plus_bisection.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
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

// Exact refusal reason on pick_offload_plan / find_cell (never clamped, never
// silently falls back). Section 14 enum name: NoPlanReason.
enum class NoPlanReason {
  none,
  no_table,
  wrong_batch_kind,
  rows_out_of_range,
  context_out_of_range,
  launch_too_wide,  // fused_decode launch wider than FLYX_MAX_ROWS or wider than any candidate
};

const char* no_plan_reason_name(NoPlanReason reason) noexcept;

// Lookup result returned by pick_offload_plan. plan == nullptr iff
// no_plan != NoPlanReason::none. When built from L2 QuotedCandidates, BOTH
// live edge quotes (outward_quote and return_quote) plus the return
// QuoteRequest / return plan / return fence are exposed directly for L4.
struct PickedPlan {
  const OffloadPlan* plan = nullptr;
  NoPlanReason no_plan = NoPlanReason::none;
  const QuoteRef* outward_quote = nullptr;
  const QuoteRef* return_quote = nullptr;
  const QuoteRequest* return_quote_request = nullptr;
  const OffloadPlan* return_plan = nullptr;
  uint64_t return_fence_bytes = 0;
  bool operator==(const PickedPlan&) const = default;
};

// Caller-owned scratch buffer for zero-allocation multi-survivor and
// fused_decode lookup, plus per-unit plan trace inspection. Call
// table.init_scratch(scratch) before steady-state lookups so all vectors
// (passes, LayerWork stages + depends_on, ExpertRowCounts, ScheduleScratch,
// survivor prices) are pre-reserved.
struct PickScratch {
  struct EvaluatedSurvivor {
    const OffloadPlan* plan = nullptr;
    int candidate_index = -1;
    double total_ms = 0;
    double move_out_ms = 0;
    double pass_ms = 0;
    double move_back_ms = 0;
    double noise_ms = 0;
    bool ok = false;
    bool operator==(const EvaluatedSurvivor&) const = default;
  };
  std::vector<EvaluatedSurvivor> evaluated;
  std::vector<PricedCandidate> priced_candidates;
  PassList passes;
  PassPricerScratch pricing;
  const struct PlanCell* cell = nullptr;
  int steps_taken = 0;
  int picked_survivor_index = -1;
  int fused_moves_pruned_by_bound = 0;  // fused_decode: move candidates dropped by round_trip >= best_stay
  double picked_total_ms = 0;
  double picked_move_out_ms = 0;
  double picked_pass_ms = 0;
  double picked_move_back_ms = 0;
  double picked_noise_ms = 0;

  void reserve(size_t max_survivors, size_t max_passes = 16, size_t n_layers = 1, size_t max_experts = 0,
               size_t max_stages_per_layer = 16, size_t max_slots = 1, size_t max_work_passes = 1,
               size_t max_cpu_stages = 0, size_t min_ram_intervals = 0) {
    evaluated.reserve(max_survivors);
    priced_candidates.reserve(max_survivors);
    passes.passes.reserve(std::max<size_t>(1, max_passes));
    pricing.reserve(max_work_passes, n_layers, max_experts, max_stages_per_layer, max_slots, max_cpu_stages,
                    min_ram_intervals);
  }

  size_t allocated_bytes() const {
    return evaluated.capacity() * sizeof(EvaluatedSurvivor) +
           priced_candidates.capacity() * sizeof(PricedCandidate) +
           passes.passes.capacity() * sizeof(PassShape) + pricing.allocated_bytes();
  }
};

// One measured point on the startup t_price rows ladder (Section 5).
struct TPricePoint {
  int rows = 1;
  double ms = 0.0;
  bool operator==(const TPricePoint&) const = default;
};

// The build domain:
// - single: (context_length c, rows r) with 1 <= r <= rows_max and c + r <= ctx_max
// - fused_decode: no table; 1 <= R <= min(rows_max, FLYX_MAX_ROWS) and each
//   request has req.context_length + req.rows <= ctx_max.
struct PlanDomain {
  BatchKind kind = BatchKind::single;
  int rows_max = 1;            // single: largest unit accepted; fused: capped by FLYX_MAX_ROWS
  int ctx_max = 0;             // context_limit: c + r <= ctx_max
  double t_price_ms = 0;       // fallback scalar t_price when t_price_ladder is empty; <= 0 gives K = 1
  bool collect_trace = false;  // off by default; when true, collects series/bases/dropped dumps
  std::vector<TPricePoint> t_price_ladder;  // startup measured t_price(rows) monotone series
  double fused_t_price_ms = 0;              // startup measured t_price for fused_decode at FLYX_MAX_ROWS

  // Reads t_price(rows) as a monotone two-rule series from t_price_ladder (or
  // falls back to scalar t_price_ms when the ladder is empty).
  double t_price_at(int rows) const;

  bool operator==(const PlanDomain&) const = default;
};

// Which implementation built the table, for every seam (logged, shadowed, and
// traced).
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
  const char* table = "";
  bool operator==(const PlanSeamNames&) const = default;
};

// One surviving candidate inside a closed cell, sorted by (price_lo, candidate_index).
struct CellSurvivor {
  OffloadPlan plan;
  int candidate_index = 0;
  double price_lo = 0;
  double move_out_lo_ms = 0;
  double pass_lo_ms = 0;
  double move_back_lo_ms = 0;
  double noise_lo_ms = 0;
  double price_hi = 0;
  double move_out_hi_ms = 0;
  double pass_hi_ms = 0;
  double move_back_hi_ms = 0;
  double noise_hi_ms = 0;
  bool operator==(const CellSurvivor&) const = default;
};

// One candidate dropped from a cell (price_lo > best_hi, within noise width,
// or deduped/unpriceable), populated when PlanDomain::collect_trace is true.
struct CellDropped {
  OffloadPlan plan;
  double price_lo = 0;
  double best_hi = 0;
  std::string reason;
  bool operator==(const CellDropped&) const = default;
};

// One final cell (single-request table only): inclusive bounds on rows
// (axis 0) and context_length (axis 1), surviving candidates (<= K(cell) on
// multi-point cells, 1 on 1x1), summary fields from survivors[0], per-cell
// K(cell) budget telemetry, and runner-up bounds.
struct PlanCell {
  int rows_lo = 0, rows_hi = 0;         // inclusive
  int64_t ctx_lo = 0, ctx_hi = 0;       // inclusive (context_length)
  bool unreachable = false;             // rows_lo + ctx_lo > ctx_max (never hit in domain)
  double best_hi = 0;
  double best_hi_noise_ms = 0;          // noise width of best_hi used for Section 5 step 4 pruning
  int k_budget = 1;                     // per-cell K(cell) = max(1, floor(budget_ms / t_price_ms))
  double budget_ms = 0;                 // 0.01 * min_possible_price(cell)
  double t_price_ms = 0;                // t_price(rows_hi) read from the startup ladder
  std::vector<CellSurvivor> survivors;  // sorted by (price_lo, candidate_index)
  OffloadPlan plan;                     // survivors[0].plan when non-empty
  double price = 0;                     // survivors[0].price_hi
  double move_out_ms = 0;
  double pass_ms = 0;
  double move_back_ms = 0;
  double noise_ms = 0;                  // survivors[0].noise_hi_ms
  double runner_up_hi = -1.0;
  double runner_up_lo = -1.0;
  std::vector<CellDropped> dropped;     // populated only when collect_trace is true
  bool operator==(const PlanCell&) const = default;
};

// One series the build read, with the measured points behind every bound.
struct SeriesTrace {
  std::string scope;  // kernel/device/precision/threads
  std::string axis;   // "rows", "context_length", or "bytes"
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

// Precomputed fused_decode candidate materialized at exact launch width R
// (zero-alloc exact pricing at lookup; fused_decode has NO table / NO cells).
struct FusedCandidateEntry {
  OffloadPlan plan;                // exact rows_per_pass == R
  int source_candidate_index = 0;  // index into candidates / plan_layer_inputs
  std::string placement_id;        // precomputed placement id for StageSchedule
  PrecomputedMove move;            // precomputed round-trip move cost for this plan
};

// Immutable single-request 2D cell-bisection table with K-survivor closure,
// or (for BatchKind::fused_decode) a tableless exact zero-alloc pricer handle.
// Owns bound copies of its PassPricer, MoveCost, and chooser so multi-survivor
// and fused_decode lookup use the exact pricer and move cost it was built with.
struct PlanTable {
  static constexpr size_t kMaxLookupRamIntervals = ScheduleScratch::kMaxLookupRamIntervals;

  static const char* implementation_name();  // recorded in the table, printed in logs/trace

  PlanTable() = default;
  PlanTable(const PlanTable& o);
  PlanTable& operator=(const PlanTable& o);
  PlanTable(PlanTable&& o) noexcept;
  PlanTable& operator=(PlanTable&& o) noexcept;
  ~PlanTable() = default;

  static std::optional<PlanTable> build(const PlanDomain& domain, const std::vector<OffloadPlan>& plans,
                                        const PassPricer& pricer, const MoveCost& moves,
                                        int (*chooser)(std::span<const PricedCandidate>) = choose,
                                        std::string* missing = nullptr, const std::string& reason = "",
                                        const char* chooser_name = nullptr,
                                        std::span<const LayerResidency> start_residency = {},
                                        std::span<const LayerResidency> end_residency = {});
  static std::optional<PlanTable> build(const PlanDomain& domain, const std::vector<QuotedCandidate>& quoted,
                                        const PassPricer& pricer, const MoveCost& moves,
                                        int (*chooser)(std::span<const PricedCandidate>) = choose,
                                        std::string* missing = nullptr, const std::string& reason = "",
                                        const char* chooser_name = nullptr,
                                        std::span<const LayerResidency> start_residency = {},
                                        std::span<const LayerResidency> end_residency = {});
  static std::optional<PlanTable> build(const PlanDomain& domain, const MemoryTable& memory_table,
                                        const PassPricer& pricer, const MoveCost& moves,
                                        int (*chooser)(std::span<const PricedCandidate>) = choose,
                                        std::string* missing = nullptr, const std::string& reason = "",
                                        const char* chooser_name = nullptr,
                                        std::span<const LayerResidency> start_residency = {},
                                        std::span<const LayerResidency> end_residency = {});

  void init_scratch(PickScratch& scratch) const {
    scratch.reserve(max_cell_survivors, scratch_max_passes, scratch_n_layers, scratch_max_experts,
                    scratch_max_stages_per_layer, scratch_max_slots, scratch_max_work_passes,
                    scratch_max_cpu_stages, required_ram_interval_cap);
  }

  bool valid = false;
  PlanDomain domain;
  BakedState baked;
  PlanSeamNames seams;
  std::string reason;  // why the table was (re)built
  int k_survivors = 1;
  double shortest_unit_ms = 0;
  double budget_ms = 0;
  size_t max_cell_survivors = 0;
  size_t leaf_count = 0;
  std::vector<std::pair<int, size_t>> k_histogram;  // sorted (K(cell), count) across reachable leaves
  size_t k_1_slow_pricer_cells = 0;                 // cells forced to K=1 because t_price(hi) > 1% unit time
  // Sizing hints computed at build time strictly from reachable multi-survivor
  // cells (or 1 pass for fused_decode) for bounded zero-alloc PickScratch::reserve.
  size_t scratch_max_passes = 1;
  size_t scratch_max_work_passes = 1;
  size_t scratch_n_layers = 1;
  size_t scratch_max_experts = 0;
  size_t scratch_max_stages_per_layer = 16;
  size_t scratch_max_slots = 1;
  size_t scratch_max_cpu_stages = 0;
  // Provable worst-case shared-RAM interval capacity across all final
  // multi-survivor cells (<= kMaxLookupRamIntervals; over-budget cells are
  // bisected to a single winner at build time so lookup never reallocates).
  size_t required_ram_interval_cap = 32;
  std::vector<int> row_edges;             // sorted unique domain breakpoints (single)
  std::vector<int64_t> ctx_edges;         // sorted unique context_length breakpoints (single)
  std::vector<SeriesTrace> series;        // populated when domain.collect_trace
  std::vector<ValueBasis> value_bases;    // populated when domain.collect_trace

  // L2-issued request-bound candidates + precomputed static per-candidate
  // metadata (indexed by CellSurvivor::candidate_index) for zero-alloc lookup.
  std::vector<QuotedCandidate> candidates;
  bool has_quoted_candidates = false;
  std::vector<std::vector<interfaces::LayerPlacementInput>> plan_layer_inputs;
  std::vector<std::string> plan_placement_ids;
  std::vector<PrecomputedMove> plan_moves;

  // Fused-decode tableless exact pricer lists (indexed by launch rows R in 1..FLYX_MAX_ROWS).
  // Empty on BatchKind::single; nodes is empty on BatchKind::fused_decode.
  std::array<std::vector<FusedCandidateEntry>, FLYX_MAX_ROWS + 1> fused_stay_by_rows;
  std::array<std::vector<FusedCandidateEntry>, FLYX_MAX_ROWS + 1> fused_move_by_rows;

  struct Node {
    bool leaf = true;
    bool rows_axis = true;  // valid where !leaf
    int64_t split = 0;      // valid where !leaf
    int left = -1, right = -1;
    PlanCell cell;          // valid where leaf
    bool operator==(const Node&) const = default;
  };
  std::vector<Node> nodes;

  // Owned lookup pricer/moves/chooser (rebound to `this->baked` on copy/move).
  std::optional<PassPricer> lookup_pricer;
  std::optional<MoveCost> lookup_moves;
  int (*lookup_chooser)(std::span<const PricedCandidate>) = choose;
};

// Binary walk to the leaf cell for an in-domain single-request key. Zero
// allocation, bounded steps, no clamping, no fallback. Sets *reason_out on
// refusal (returns nullptr). Always returns no_table for fused_decode (no table).
const PlanCell* find_cell(const PlanTable& table, const WorkKey& key, int* steps_taken = nullptr,
                          NoPlanReason* reason_out = nullptr) noexcept;

// Exact Section-5 lookup:
// - single: descends the tree, returns single survivor directly, or prices
//   <= K survivors into `scratch` and returns cheapest (ties -> candidate order).
// - fused_decode: prices stay candidates (at most 3 cold paths, width == R)
//   and any move candidate whose round-trip move cost < best stay price directly
//   from key.requests into `scratch` (zero-alloc, no table).
// Returns {nullptr, reason} on domain/batch mismatch.
PickedPlan pick_offload_plan(const PlanTable& table, const WorkKey& key, PickScratch& scratch);

}  // namespace flyx::plan
