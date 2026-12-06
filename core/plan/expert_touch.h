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

// One measured point for a (layer, resident-experts) series: r rows touched
// `distinct` non-resident experts serving `touched_rows` non-resident rows.
struct ExpertTouchPoint {
  int rows = 0;
  int distinct = 0;
  double touched_rows = 0.0;
  bool operator==(const ExpertTouchPoint&) const = default;
};

// Expert touch source seam (section 13): one small interface, exactly one
// implementation today (the physical bound tightened by measured points),
// dedicated unit tests in tests/core/plan/expert_touch_test.cpp. Callers,
// other seams and the lookup path do not change when a second implementation
// (a different router model, per-domain stats) replaces this one.
class ExpertTouchSource {
 public:
  // Which implementation built the numbers (recorded in PlanTable, printed in
  // logs and the plan trace).
  static const char* implementation_name();

  // The layer's static shape: routed experts and top-k. Must precede any
  // query for the layer.
  void set_layer(int layer, int n_experts, int top_k);
  // One measured (rows -> distinct/touched) point for a resident count.
  // Router-hit recording (core/exec fill-as-run) feeds this in Step 4; until
  // then only the physical bound answers.
  void record(int layer, int resident_experts, const ExpertTouchPoint& point);
  // The bound for `rows` rows at `resident_experts` resident experts:
  // distinct <= min(n_non_resident, rows * top_k), touched <= rows * top_k,
  // tightened by the recorded points (two rules: touches never fall as rows
  // grow, touches per row never rise). Measured points tighten the physical
  // bound; they never loosen it. Unknown layer: {-1, -1} (refuse).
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

// Canonical per-expert rows realizing an ExpertTouch bound: the first D cold
// experts (in the given order) share T rows evenly, every other expert serves
// none. Any D-subset gives the same stage time under the fixed-read plus
// per-row kernel model; this one is deterministic for logs and tests.
std::vector<double> bound_rows_per_expert(int n_experts, const std::vector<int>& cold_experts,
                                          const ExpertTouch& touch);

}  // namespace flyx::plan
