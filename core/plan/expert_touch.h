// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// L1 expert touch source (2D offload): how many experts r rows touch.
// Section 6 of docs/design/offload-plan.md: the physical upper bound,
// tightened by measured (rows, distinct, touched-rows) points. Pure C++ with
// zero backend calls and zero clocks.
#pragma once

#include <vector>

namespace flyx::plan {

// Aggregates for one MoE layer: distinct non-resident experts touched (D)
// and non-resident routed rows (T). With expert kernels whose time is a fixed
// weight-read cost plus a per-row cost, D and T fix the expert stage's time
// whether the hot rows are concentrated or spread.
struct ExpertTouch {
  // distinct < 0: unknown (the layer was never registered); the caller refuses.
  int distinct = -1;
  double touched_rows = -1.0;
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
  // mean E[D] and E[T] from points with sample_count >= 2 (two rules between
  // measured points: never falls as rows grow, per row never rises), clipped
  // by physical_bound. Unmeasured (or only 1-unit points): returns
  // physical_bound. Unknown layer: {-1, -1} (refuse).
  ExpertTouch expert_touch(int layer, int resident_experts, int rows) const;

 private:
  struct LayerShape {
    int layer = -1;
    int n_experts = 0;
    int top_k = 0;
  };
  struct Series {
    int layer = -1;
    int resident_experts = -1;
    std::vector<ExpertTouchPoint> points;
  };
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

}  // namespace flyx::plan
