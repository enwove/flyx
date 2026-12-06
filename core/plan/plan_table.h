// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Plan table (2D offload): build once over the unit domain in the background,
// look up per unit with zero allocation and bounded steps. Section 5 of
// docs/design/offload-plan.md: cells whose edges are all measured
// breakpoints, on rows and on context; every candidate priced at the upper
// and lower corner; same cheapest at both corners finalizes the cell with the
// upper-corner price; otherwise the cell bisects on the axis where the winners
// differ, down to one row and one context position. Section 13 seam: one small
// interface, exactly one implementation today (cells + bisection), dedicated
// unit tests in tests/core/plan/plan_table_test.cpp. A different index (more
// axes, another refinement rule) replaces it here. The lookup signature stays.
// Pure reads after build: the lookup path has no seams (it reads the table
// only), zero allocation, bounded steps, and never rank-on-miss.
#pragma once

#include <cstddef>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "core/plan/baked_state.h"
#include "core/plan/choose.h"
#include "core/plan/move_cost.h"
#include "core/plan/offload_plan.h"
#include "core/plan/pass_pricer.h"
#include "core/plan/stage_schedule.h"
#include "core/plan/time_source.h"
#include "core/plan/work_key.h"

namespace flyx::plan {

// The build domain: batch kind, then rows R and context C. For `single`,
// callers pass (c, r) with c in [0, ctx_max] and r in [1, rows_max]. The
// `fused_decode` table is over R <= FLYX_MAX_ROWS with C ranging over the
// rows-weighted mean context.
struct PlanDomain {
  BatchKind kind = BatchKind::single;
  int rows_max = 1;  // single: largest unit the engine accepts
  int ctx_max = 0;   // single: context limit; fused: mean-context range cap
  bool operator==(const PlanDomain&) const = default;
};

// Which implementation built the table, for every seam (logged, shadowed, and
// traced). The candidate source reads "explicit_plan_list" until Commit 6
// wires CandidateSource::enumerate.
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

// One final cell: integer bounds on both axes, the winning plan at the upper
// corner (its price bounds every unit in the cell: price only rises with rows
// and context), its price parts, and the runner-up's price at both corners
// (why it lost).
struct PlanCell {
  int rows_lo = 0, rows_hi = 0;  // inclusive
  int ctx_lo = 0, ctx_hi = 0;    // inclusive
  OffloadPlan plan;
  double price = 0;  // upper-corner price
  double move_out_ms = 0;
  double pass_ms = 0;  // sum over the priced passes
  double move_back_ms = 0;
  double runner_up_hi = 0;  // runner-up total at the upper corner
  double runner_up_lo = 0;  // runner-up total at the lower corner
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

// Every priced stage value behind the build, deduped by (scope, basis): which
// series each value read and whether it was a measured point or a two-rule
// bound between two points. For the plan trace.
struct ValueBasis {
  std::string scope;
  std::string basis;
  bool operator==(const ValueBasis&) const = default;
};

// The lookup table: an immutable k-d partition of the domain (binary search on
// the row edges, then on the context edges within that row band), the baked
// state it was built for, and everything the plan trace prints.
struct PlanTable {
  static const char* implementation_name();  // recorded in the table, printed in logs/trace

  // Builds the table: measures breakpoints on rows and context, prices every
  // candidate at each cell's upper and lower corner (moves from MoveCost,
  // passes from PassPricer over split_passes), keeps the cheapest at both
  // corners or bisects down to 1x1. Chooser picks per corner (default: the one
  // lowest-total-price implementation). Returns nullopt where a cell has no
  // priceable candidate, naming every missing scope in `missing`.
  static std::optional<PlanTable> build(const PlanDomain& domain, const std::vector<OffloadPlan>& plans,
                                        const PassPricer& pricer, const MoveCost& moves,
                                        int (*chooser)(std::span<const PricedCandidate>) = choose,
                                        std::string* missing = nullptr,
                                        const std::string& reason = "");
  bool valid = false;
  PlanDomain domain;
  BakedState baked;
  PlanSeamNames seams;
  std::string reason;  // why the table was (re)built
  std::vector<int> row_edges;  // sorted unique domain breakpoints (trace + bound checks)
  std::vector<int> ctx_edges;
  std::vector<SeriesTrace> series;  // every series the build read, with points
  std::vector<ValueBasis> value_bases;  // deduped (scope, basis) behind priced values, for the trace
  // k-d partition: interior nodes split one axis, leaves hold cells.
  struct Node {
    bool leaf = true;
    bool rows_axis = true;  // valid where !leaf
    int split = 0;          // valid where !leaf
    int left = -1, right = -1;
    PlanCell cell;  // valid where leaf
    bool operator==(const Node&) const = default;
  };
  std::vector<Node> nodes;
  bool operator==(const PlanTable&) const = default;
};

// Binary walk to the cell holding the key (single: (c, r); fused: (R, A) via
// the rows-weighted mean context). Zero allocation, bounded steps (tree
// depth), no seams. Returns null with steps_taken set where the key is outside
// the domain (the caller clamps; every domain point hits a cell, so there is
// never a rank-on-miss).
const PlanCell* find_cell(const PlanTable& table, const WorkKey& key, int* steps_taken = nullptr) noexcept;

// Microsecond lookup: the best plan for the key. Zero allocation, bounded
// steps, no seams on the path.
const OffloadPlan& pick_offload_plan(const PlanTable& table, const WorkKey& key);

// Convenience overload for `single` (c, r); fused callers pass (R, A).
// Pure arithmetic (no allocation): identical to make_single_key(rows, context).
inline const OffloadPlan& pick_offload_plan(const PlanTable& table, int context_or_mean, int rows) {
  WorkKey key;
  key.kind = BatchKind::single;
  key.rows = rows;
  key.attention_work =
      double(rows) * double(context_or_mean) + double(rows) * double(rows + 1) / 2.0;
  return pick_offload_plan(table, key);
}

}  // namespace flyx::plan
