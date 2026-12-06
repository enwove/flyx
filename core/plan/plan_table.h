// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Plan table (2D offload): build once over the unit domain in the background,
// look up per unit with zero allocation and bounded steps. Section 5 of
// docs/design/offload-plan.md: K-survivor cell closure over initial grid edges
// (measured breakpoints + split_passes non-tail rule boundaries) and larger-
// span bisection down to 1x1. `K = max(1, floor(budget / t_price))` with
// `budget = 1%` of the shortest unit's priced time (1 row, ctx 0 under R0).
// Multi-survivor cells price <= K survivors into the caller's PickScratch.
// Explicit NoPlanReason refusal on domain/kind mismatch: zero clamping, zero
// fallback, zero leaf scan. Section 13 seam: cells_plus_bisection.
#pragma once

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
#include "core/plan/split_passes.h"
#include "core/plan/stage_schedule.h"
#include "core/plan/time_source.h"
#include "core/plan/work_key.h"

namespace flyx::plan {

// Exact refusal reason on pick_offload_plan / find_cell (never clamped, never
// silently falls back). Section 14 enum name: NoPlanReason.
enum class NoPlanReason {
  none,
  no_table,
  wrong_batch_kind,
  rows_out_of_range,
  context_out_of_range,
  attention_work_out_of_range,
};

const char* no_plan_reason_name(NoPlanReason reason) noexcept;

// Lookup result returned by pick_offload_plan. plan == nullptr iff
// no_plan != NoPlanReason::none.
struct PickedPlan {
  const OffloadPlan* plan = nullptr;
  NoPlanReason no_plan = NoPlanReason::none;
  bool operator==(const PickedPlan&) const = default;
};

// Caller-owned scratch buffer for zero-allocation multi-survivor lookup and
// per-unit plan trace inspection.
struct PickScratch {
  struct EvaluatedSurvivor {
    const OffloadPlan* plan = nullptr;
    double total_ms = 0;
    double move_out_ms = 0;
    double pass_ms = 0;
    double move_back_ms = 0;
    bool ok = false;
    bool operator==(const EvaluatedSurvivor&) const = default;
  };
  std::vector<EvaluatedSurvivor> evaluated;
  std::vector<PricedCandidate> priced_candidates;
  PassList passes;
  const struct PlanCell* cell = nullptr;
  int steps_taken = 0;
  int picked_survivor_index = -1;
  double picked_total_ms = 0;
  double picked_move_out_ms = 0;
  double picked_pass_ms = 0;
  double picked_move_back_ms = 0;

  void reserve(size_t max_survivors) {
    evaluated.reserve(max_survivors);
    priced_candidates.reserve(max_survivors);
  }
};

// The build domain:
// - single: (context_length c, rows r) with 1 <= r <= rows_max and c + r <= ctx_max
// - fused_decode: (total rows R, attention_work A) with 1 <= R <= min(rows_max, FLYX_MAX_ROWS)
//   and R <= A <= R * ctx_max.
struct PlanDomain {
  BatchKind kind = BatchKind::single;
  int rows_max = 1;       // single: largest unit accepted; fused: capped by FLYX_MAX_ROWS
  int ctx_max = 0;        // context_limit for single (c + r <= ctx_max) and fused (A <= R * ctx_max)
  double t_price_ms = 0;  // measured time to price one candidate at one key; <= 0 gives K = 1
  bool collect_trace = true;  // when false, skips trace-only series/bases/dropped dumps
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
  double price_hi = 0;
  double move_out_hi_ms = 0;
  double pass_hi_ms = 0;
  double move_back_hi_ms = 0;
  bool operator==(const CellSurvivor&) const = default;
};

// One candidate dropped from a cell (price_lo > best_hi, or deduped/unpriceable),
// populated when PlanDomain::collect_trace is true.
struct CellDropped {
  OffloadPlan plan;
  double price_lo = 0;
  double best_hi = 0;
  std::string reason;
  bool operator==(const CellDropped&) const = default;
};

// One final cell: inclusive bounds on rows (axis 0) and context_length /
// attention_work (axis 1), surviving candidates (<= K on multi-point cells, 1 on
// 1x1), summary fields from survivors[0], and runner-up bounds.
struct PlanCell {
  int rows_lo = 0, rows_hi = 0;         // inclusive
  int64_t ctx_lo = 0, ctx_hi = 0;       // inclusive (single: context_length; fused: attention_work)
  bool unreachable = false;             // single: rows_lo + ctx_lo > ctx_max (never hit in domain)
  double best_hi = 0;
  std::vector<CellSurvivor> survivors;  // sorted by (price_lo, candidate_index)
  OffloadPlan plan;                     // survivors[0].plan when non-empty
  double price = 0;                     // survivors[0].price_hi
  double move_out_ms = 0;
  double pass_ms = 0;
  double move_back_ms = 0;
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

// Immutable 2D cell-bisection table with K-survivor closure. Owns bound copies
// of its PassPricer, MoveCost, and chooser so multi-survivor lookup uses the
// exact pricer and move cost the table was built with.
struct PlanTable {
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
  static std::optional<PlanTable> build(const PlanDomain& domain, const MemoryTable& memory_table,
                                        const PassPricer& pricer, const MoveCost& moves,
                                        int (*chooser)(std::span<const PricedCandidate>) = choose,
                                        std::string* missing = nullptr, const std::string& reason = "",
                                        const char* chooser_name = nullptr,
                                        std::span<const LayerResidency> start_residency = {},
                                        std::span<const LayerResidency> end_residency = {});

  void init_scratch(PickScratch& scratch) const { scratch.reserve(max_cell_survivors); }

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
  std::vector<int> row_edges;      // sorted unique domain breakpoints
  std::vector<int64_t> ctx_edges;  // context_length (single) or attention_work (fused_decode)
  std::vector<SeriesTrace> series;        // populated when domain.collect_trace
  std::vector<ValueBasis> value_bases;    // populated when domain.collect_trace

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

// Binary walk to the leaf cell for an in-domain key. Zero allocation, bounded
// steps, no clamping, no fallback. Sets *reason_out on refusal (returns nullptr).
const PlanCell* find_cell(const PlanTable& table, const WorkKey& key, int* steps_taken = nullptr,
                          NoPlanReason* reason_out = nullptr) noexcept;

// Exact Section-5 lookup: descends the tree, returns single survivor directly,
// or prices <= K survivors into `scratch` and returns cheapest (ties ->
// candidate order). Returns {nullptr, reason} on domain/batch mismatch.
PickedPlan pick_offload_plan(const PlanTable& table, const WorkKey& key, PickScratch& scratch);

}  // namespace flyx::plan
