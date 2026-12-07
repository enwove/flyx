// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// L1 expert touch source (2D offload): how many experts r rows touch.
// Section 6 of docs/design/offload-plan.md: the physical upper bound,
// tightened by measured (rows, distinct, touched-rows) points. Pure C++ with
// zero backend calls and zero clocks.
#pragma once

#include <cstdint>
#include <span>
#include <vector>

#include "core/interfaces/layer_work.h"

namespace flyx::plan {

// Whether an ExpertTouch is the physical upper bound (sole bound for capacity/
// buffers/fit) or a measured pricing mean (pricing data only, never a capacity
// bound).
enum class ExpertTouchKind { unknown = 0, physical_bound = 1, measured_mean = 2 };

// Aggregates for one MoE layer: distinct non-resident experts touched (D)
// and non-resident routed rows (T). With expert kernels whose time is a fixed
// weight-read cost plus a per-row cost, D and T fix the expert stage's time
// whether the hot rows are concentrated or spread.
struct ExpertTouch {
  // distinct < 0: unknown (the layer was never registered); the caller refuses.
  int distinct = -1;
  double touched_rows = -1.0;
  ExpertTouchKind kind = ExpertTouchKind::unknown;
  bool operator==(const ExpertTouch&) const = default;
};

// One measured point for a (layer, resident-experts) series: mean distinct
// non-resident experts touched E[D] and mean non-resident rows E[T] at `rows`
// across `sample_count` units. A point enters pricing only once sample_count >= 2.
struct ExpertTouchPoint {
  int rows = 0;
  double distinct = 0.0;
  double touched_rows = 0.0;
  int sample_count = 1;
  bool operator==(const ExpertTouchPoint&) const = default;
};

// Expert touch source seam (section 13): one small interface, exactly one
// implementation today (mean pricing from >=2-unit series clipped by the
// physical bound), dedicated unit tests in tests/core/plan/expert_touch_test.cpp.
// Callers, other seams and the lookup path do not change when a second
// implementation (a different router model, per-domain stats) replaces this one.
class ExpertTouchSource {
 public:
  // Which implementation built the numbers (recorded in PlanTable, printed in
  // logs and the plan trace).
  static const char* implementation_name();

  // The layer's static shape: routed experts and top-k. Must precede any
  // query for the layer.
  void set_layer(int layer, int n_experts, int top_k);
  // Accumulates a measured (rows -> distinct/touched) observation into the
  // running mean for (layer, resident_experts, rows). Router-hit recording
  // (core/exec fill-as-run) feeds this in Step 4.
  void record(int layer, int resident_experts, const ExpertTouchPoint& point);
  // Physical upper bound ONLY (valid for every request: buffer/workspace
  // sizes, fits, memory quotes). Never reads measured router points.
  ExpertTouch physical_bound(int layer, int resident_experts, int rows) const;
  // Pricing count for `rows` rows at `resident_experts` resident experts:
  // when `rows` has an eligible measured point (sample_count >= 2), returns
  // its OWN exact measured mean clipped only by physical_bound (never
  // overwritten by another width). Between healthy measured widths, applies
  // Fix-2 two-rule interpolation (excluding contradictory rule-(a) pairs and
  // dropping rule-(b) broken rays), clipped by physical_bound. Unmeasured (or
  // no healthy points): returns physical_bound. Unknown layer: {-1, -1, unknown}.
  // Zero heap allocations.
  ExpertTouch expert_touch(int layer, int resident_experts, int rows) const;
  // Distinct measured row widths (sample_count >= 2) across all series, so
  // PlanTable::build can place cell boundaries on them.
  std::vector<int> measured_row_widths() const;

  struct RecordedPoint {
    int layer = -1;
    int resident_experts = 0;
    ExpertTouchPoint point;
    bool operator==(const RecordedPoint&) const = default;
  };
  // Returns all accumulated (layer, resident_experts, point) entries in order.
  std::vector<RecordedPoint> recorded_points() const;
  // Returns the exact stored observation at (layer, resident_experts, rows), or nullptr.
  const ExpertTouchPoint* exact_point(int layer, int resident_experts, int rows) const;

 private:
  struct LayerShape {
    int layer = -1;
    int n_experts = 0;
    int top_k = 0;
  };
  struct Series {
    int layer = -1;
    int resident_experts = -1;
    std::vector<ExpertTouchPoint> points;  // sorted ascending by rows
    // Precomputed Fix-2 healthy point indices (into `points`) for D and T so
    // expert_touch() executes with zero heap allocations.
    std::vector<size_t> d_healthy;
    std::vector<size_t> t_healthy;
    // Adjacent eligible pair rule-(b) drop flags (parallel to eligible pairs).
    std::vector<std::pair<size_t, size_t>> d_b_dropped;
    std::vector<std::pair<size_t, size_t>> t_b_dropped;
  };
  static void finalize_series(Series& s);
  std::vector<LayerShape> layers_;
  std::vector<Series> series_;
};

// Canonical per-expert rows realizing an ExpertTouch bound for cold experts
// ONLY (kept for direct cold-only unit checks).
std::vector<double> bound_rows_per_expert(int n_experts, const std::vector<int>& cold_experts,
                                          const ExpertTouch& touch);

// Canonical per-expert rows populating BOTH hot resident experts (r * top_k - T
// distributed across touched resident experts) AND cold non-resident experts
// (D, T from `touch`), so both hot and cold expert GEMMs are priced.
std::vector<double> bound_rows_per_expert(int n_experts, int top_k, int rows, const std::vector<int>& gpu_experts,
                                          const std::vector<int>& cold_experts, const ExpertTouch& touch);

// Zero-allocation in-place writer reusing `out`'s existing capacity.
void bound_rows_per_expert_into(int n_experts, int top_k, int rows, std::span<const int> gpu_experts,
                                std::span<const int> cold_experts, const ExpertTouch& touch,
                                std::vector<double>& out);

// O(1) scalar expert summary (Section 6: E[D], E[T]) matching
// bound_rows_per_expert_into without constructing per-expert vectors.
interfaces::LayerWorkInput::ScalarExpertSummary scalar_expert_summary(int n_experts, int top_k, int rows,
                                                                      int resident_count, const ExpertTouch& touch);

}  // namespace flyx::plan
