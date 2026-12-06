// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// L1 expert touch source (2D offload): definitions. See expert_touch.h.
#include "core/plan/expert_touch.h"

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace flyx::plan {

const char* ExpertTouchSource::implementation_name() {
  return "physical_bound_tightened_by_measured_series";
}

void ExpertTouchSource::set_layer(int layer, int n_experts, int top_k) {
  for (auto& l : layers_) {
    if (l.layer == layer) {
      l.n_experts = n_experts;
      l.top_k = top_k;
      return;
    }
  }
  layers_.push_back(LayerShape{layer, n_experts, top_k});
}

void ExpertTouchSource::record(int layer, int resident_experts, const ExpertTouchPoint& point) {
  if (point.rows <= 0 || point.distinct < 0 || !(point.touched_rows >= 0)) return;
  for (auto& s : series_) {
    if (s.layer == layer && s.resident_experts == resident_experts) {
      s.points.push_back(point);
      return;
    }
  }
  Series s;
  s.layer = layer;
  s.resident_experts = resident_experts;
  s.points.push_back(point);
  series_.push_back(std::move(s));
}

ExpertTouch ExpertTouchSource::expert_touch(int layer, int resident_experts, int rows) const {
  if (rows <= 0) return ExpertTouch{0, 0.0};
  const LayerShape* shape = nullptr;
  for (const auto& l : layers_) {
    if (l.layer == layer) {
      shape = &l;
      break;
    }
  }
  if (!shape || shape->n_experts <= 0 || shape->top_k <= 0) return ExpertTouch{-1, -1.0};
  const int non_resident = std::max(0, shape->n_experts - resident_experts);
  const int64_t pairs = int64_t(rows) * int64_t(shape->top_k);
  // Physical upper bound (always valid): distinct non-resident experts touched
  // <= min(n_non_resident, r * top_k); non-resident routed rows <= r * top_k.
  int distinct = int(std::min<int64_t>(int64_t(non_resident), pairs));
  double touched = double(pairs);
  // Tighten with the recorded points for this (layer, resident) series. Touches
  // never fall as rows grow (rule a) and touches per row never rise (rule b):
  // a point at more rows caps this row count; a point at fewer rows scales up.
  // Measured points tighten the physical bound; min() never loosens it.
  for (const auto& s : series_) {
    if (s.layer != layer || s.resident_experts != resident_experts) continue;
    for (const auto& p : s.points) {
      if (p.rows <= 0 || p.distinct < 0 || !(p.touched_rows >= 0)) continue;
      if (p.rows >= rows) {
        distinct = std::min(distinct, p.distinct);
        touched = std::min(touched, p.touched_rows);
      } else {
        // Rule (b): D(rows)/rows <= D(p)/p.rows, so D(rows) <= D(p)*rows/p.rows
        // (floor: D is an integer count, and D(rows) <= rhs forces D(rows) <=
        // floor(rhs)); same ratio for touched rows (no floor: a double).
        distinct = std::min(distinct, int(double(p.distinct) * double(rows) / double(p.rows)));
        touched = std::min(touched, p.touched_rows * double(rows) / double(p.rows));
      }
    }
  }
  distinct = std::max(0, distinct);
  touched = std::max(0.0, touched);
  // Each touched expert serves at most `rows` rows.
  touched = std::min(touched, double(distinct) * double(rows));
  return ExpertTouch{distinct, touched};
}

std::vector<double> bound_rows_per_expert(int n_experts, const std::vector<int>& cold_experts,
                                          const ExpertTouch& touch) {
  std::vector<double> out(size_t(std::max(0, n_experts)), 0.0);
  if (touch.distinct <= 0 || !(touch.touched_rows > 0)) return out;
  int placed = 0;
  for (int e : cold_experts) {
    if (placed >= touch.distinct) break;
    if (e < 0 || e >= n_experts) continue;
    out[size_t(e)] = touch.touched_rows / double(touch.distinct);
    ++placed;
  }
  return out;
}

}  // namespace flyx::plan
