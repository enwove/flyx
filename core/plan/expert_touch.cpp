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
  if (point.rows <= 0 || !(point.distinct >= 0) || !(point.touched_rows >= 0) || point.sample_count < 1) return;
  auto merge_into = [&](Series& s) {
    for (auto& existing : s.points) {
      if (existing.rows == point.rows) {
        const double n0 = double(existing.sample_count);
        const double n1 = double(point.sample_count);
        existing.distinct = (existing.distinct * n0 + point.distinct * n1) / (n0 + n1);
        existing.touched_rows = (existing.touched_rows * n0 + point.touched_rows * n1) / (n0 + n1);
        existing.sample_count += point.sample_count;
        return;
      }
    }
    s.points.push_back(point);
  };
  for (auto& s : series_) {
    if (s.layer == layer && s.resident_experts == resident_experts) {
      merge_into(s);
      return;
    }
  }
  Series s;
  s.layer = layer;
  s.resident_experts = resident_experts;
  s.points.push_back(point);
  series_.push_back(std::move(s));
}

ExpertTouch ExpertTouchSource::physical_bound(int layer, int resident_experts, int rows) const {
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
  const int distinct = int(std::min<int64_t>(int64_t(non_resident), pairs));
  const double touched = std::min(double(pairs), double(distinct) * double(rows));
  return ExpertTouch{distinct, touched};
}

ExpertTouch ExpertTouchSource::expert_touch(int layer, int resident_experts, int rows) const {
  const ExpertTouch phys = physical_bound(layer, resident_experts, rows);
  if (phys.distinct < 0 || rows <= 0) return phys;
  double mean_distinct = double(phys.distinct);
  double mean_touched = phys.touched_rows;
  // Section 6: measured counts set the price via mean E[D] and E[T] once a
  // point holds samples from at least 2 units. Between measured r points,
  // apply the two rules to the means and clip by the physical bound.
  for (const auto& s : series_) {
    if (s.layer != layer || s.resident_experts != resident_experts) continue;
    for (const auto& p : s.points) {
      if (p.sample_count < 2 || p.rows <= 0 || !(p.distinct >= 0) || !(p.touched_rows >= 0)) continue;
      if (p.rows >= rows) {
        mean_distinct = std::min(mean_distinct, p.distinct);
        mean_touched = std::min(mean_touched, p.touched_rows);
      } else {
        mean_distinct = std::min(mean_distinct, p.distinct * double(rows) / double(p.rows));
        mean_touched = std::min(mean_touched, p.touched_rows * double(rows) / double(p.rows));
      }
    }
  }
  const int distinct = std::clamp(int(std::ceil(mean_distinct - 1e-12)), 0, phys.distinct);
  double touched = std::clamp(mean_touched, 0.0, phys.touched_rows);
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

std::vector<double> bound_rows_per_expert(int n_experts, int top_k, int rows, const std::vector<int>& gpu_experts,
                                          const std::vector<int>& cold_experts, const ExpertTouch& touch) {
  std::vector<double> out = bound_rows_per_expert(n_experts, cold_experts, touch);
  if (n_experts <= 0 || top_k <= 0 || rows <= 0 || gpu_experts.empty()) return out;
  const double cold_rows = touch.touched_rows >= 0 ? touch.touched_rows : 0.0;
  const double hot_rows = std::max(0.0, double(rows) * double(top_k) - cold_rows);
  if (!(hot_rows > 0.0)) return out;
  const int hot_distinct = std::min<int>(
      int(gpu_experts.size()),
      std::max(1, int(std::min<int64_t>(int64_t(gpu_experts.size()), int64_t(rows) * int64_t(top_k)))));
  const double per_hot = hot_rows / double(hot_distinct);
  int placed = 0;
  for (int e : gpu_experts) {
    if (placed >= hot_distinct) break;
    if (e < 0 || e >= n_experts) continue;
    out[size_t(e)] = per_hot;
    ++placed;
  }
  return out;
}

}  // namespace flyx::plan
