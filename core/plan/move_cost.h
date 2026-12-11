// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Move cost (2D offload): what changing residency costs. Section 4 of
// docs/design/offload-plan.md: residency_change_ms(shrink, evict_bytes) +
// residency_change_ms(grow, reload_bytes), plus graph_capture_ms when the move
// invalidates graphs or the plan lacks a cached graph. Section 13 seam: one
// small interface, exactly one implementation today, dedicated unit tests in
// tests/core/plan/move_cost_test.cpp. Pure plain data in and out: no backend
// calls, no clocks.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "core/plan/baked_state.h"
#include "core/plan/memory_table.h"
#include "core/plan/offload_plan.h"
#include "core/plan/pass_pricer.h"
#include "core/plan/plan_facts.h"
#include "core/plan/time_source.h"

namespace flyx::plan {

// One priced line of a move list, grouped by (kind, action, series, has_host_copy) in order of first
// appearance. Report-only: the parts of one list sum to the PricedTime that price_move_list returns for it.
struct MoveCostPart {
  std::string kind;    // row_buffer_alloc | row_buffer_free | dense_layer | head | embed | experts | graph_capture
  std::string action;  // alloc | free | drop | bring_in | capture
  // Measured series the ms came from: serving_row_buffer_alloc/_free, preopen_row_buffer_alloc/_free,
  // pcie_d2h|pcie_h2d/pinned|pageable, residency_shrink|residency_grow, graph_capture_fixed_cost, or
  // "none (host copy)" for a drop whose host copy is already there (priced 0).
  std::string series;
  uint64_t count = 0;    // items (steps) grouped here
  uint64_t experts = 0;  // experts moved (kind experts only)
  uint64_t bytes = 0;
  bool has_host_copy = false;  // drops only: the host copy exists, so the drop moves nothing
  double ms = 0.0;
  double gb_per_s = 0.0;  // bytes / (ms * 1e6) when ms > 0, else 0
  // Exact sample behind ms: exact point (min/max/n), or rule(b) / rule(a) over the bracketing points, with
  // "[rule(b) dropped]" where the bracket lost its ray; "host_copy_free" for a free drop. Grouped items that
  // read different samples list each (with counts) or summarize counts and ranges.
  std::string sample;
  bool operator==(const MoveCostPart&) const = default;
};

struct MoveCostBreakdown {
  std::vector<MoveCostPart> parts;
  double sum_ms() const {
    double total = 0.0;
    for (const auto& part : parts) total += part.ms;
    return total;
  }
  bool operator==(const MoveCostBreakdown&) const = default;
};

class MoveCost {
 public:
  static const char* implementation_name();  // recorded in PlanPrices, printed in logs/trace

  explicit MoveCost(const TimeSource& time);

  void rebind(const TimeSource& time) { time_ = &time; }
  const TimeSource* time_source() const { return time_; }

  // Price an explicit MoveList (moves_before or moves_after). When
  // `allow_ideal_pcie` is true (Optimal solve), moves marked `ideal_pcie` are
  // priced at the measured raw PCIe series and `used_ideal_pcie_out` is set.
  // `breakdown_out` (trace/walkthrough only; nullptr on every pricing path, which then builds no strings
  // and allocates nothing for it) receives the priced parts of a successful list; on refusal it is cleared.
  PricedTime price_move_list(const MoveList& moves, const PlanFacts& facts, const PlanState& state,
                             const OffloadPlan* destination_graph_plan, bool check_graph_capture,
                             bool allow_ideal_pcie, bool* used_ideal_pcie_out = nullptr,
                             MoveCostBreakdown* breakdown_out = nullptr) const;

  // Residency part plus graph capture validated through TimeSource.
  PricedTime ms(const BakedState& from, const OffloadPlan& to,
                const PlanTrafficOverlay* quote = nullptr) const;
  PricedTime ms(const OffloadPlan& from, const BakedState& to,
                const PlanTrafficOverlay* quote = nullptr) const;

 private:
  const TimeSource* time_ = nullptr;
};

}  // namespace flyx::plan
