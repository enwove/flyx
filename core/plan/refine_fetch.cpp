// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// L1 refinement fetch source (2D offload, Scenario B): definitions. See
// refine_fetch.h. Mirrors ExpertTouchSource's Fix-2 structure for a scalar
// series: healthy points (sample_count >= 2), per-interval rule-(b) ray
// drops, exact own-width means, two-rule interpolation between, physical
// bound fallback. Pure C++ with zero backend calls and zero clocks.
#include "core/plan/refine_fetch.h"

#include <algorithm>
#include <cmath>

namespace flyx::plan {

const char* RefineFetchSource::implementation_name() { return "measured_fetch_mean_clipped_by_bound"; }

namespace {

double get_fetched(const RefineFetchPoint& p) { return p.fetched_per_row; }
double get_transfers(const RefineFetchPoint& p) { return p.transfers; }

}  // namespace

void RefineFetchSource::finalize_series(Series& s) {
  s.f_healthy.clear();
  s.t_healthy.clear();
  s.f_b_dropped.clear();
  s.t_b_dropped.clear();
  std::sort(s.points.begin(), s.points.end(),
            [](const RefineFetchPoint& a, const RefineFetchPoint& b) { return a.rows < b.rows; });
  std::vector<size_t> elig;
  for (size_t i = 0; i < s.points.size(); ++i) {
    if (s.points[i].sample_count >= 2 && s.points[i].rows > 0 && s.points[i].fetched_per_row >= 0 &&
        s.points[i].transfers >= 0) {
      elig.push_back(i);
    }
  }
  auto build_healthy = [&](double (*getter)(const RefineFetchPoint&), std::vector<size_t>& healthy_out,
                           std::vector<std::pair<size_t, size_t>>& b_dropped_out) {
    std::vector<char> excluded(elig.size(), 0);
    for (size_t i = 0; i + 1 < elig.size(); ++i) {
      const auto& lo = s.points[elig[i]];
      const auto& hi = s.points[elig[i + 1]];
      if (hi.rows <= lo.rows) continue;
      // Rule (a) break: more rows clearly faster -> excludes BOTH points from
      // interpolation (Fix-2 healthy-point rule).
      if (getter(hi) < getter(lo) - 1e-12) {
        excluded[i] = 1;
        excluded[i + 1] = 1;
        continue;
      }
      // Rule (b) break: mean per row rose -> drops only that interval's ray.
      if (getter(hi) / double(hi.rows) > getter(lo) / double(lo.rows) + 1e-12) {
        b_dropped_out.emplace_back(elig[i], elig[i + 1]);
      }
    }
    for (size_t i = 0; i < elig.size(); ++i) {
      if (!excluded[i]) healthy_out.push_back(elig[i]);
    }
  };
  build_healthy(get_fetched, s.f_healthy, s.f_b_dropped);
  build_healthy(get_transfers, s.t_healthy, s.t_b_dropped);
}

void RefineFetchSource::record(int layer, const RefineFetchPoint& point) {
  for (auto& s : series_) {
    if (s.layer == layer) {
      bool merged = false;
      for (auto& p : s.points) {
        if (p.rows == point.rows) {
          // Running mean over units (sample_count weights the old mean).
          const int n = p.sample_count + point.sample_count;
          if (n > 0) {
            p.fetched_per_row = (p.fetched_per_row * double(p.sample_count) +
                                 point.fetched_per_row * double(point.sample_count)) /
                                double(n);
            p.transfers = (p.transfers * double(p.sample_count) +
                           point.transfers * double(point.sample_count)) /
                          double(n);
            p.sample_count = n;
          }
          merged = true;
          break;
        }
      }
      if (!merged) s.points.push_back(point);
      finalize_series(s);
      return;
    }
  }
  Series s;
  s.layer = layer;
  s.points.push_back(point);
  finalize_series(s);
  series_.push_back(std::move(s));
}

namespace {

bool interp_two_rule(const std::vector<RefineFetchPoint>& pts, const std::vector<size_t>& healthy,
                     const std::vector<std::pair<size_t, size_t>>& b_dropped, int rows,
                     double (*getter)(const RefineFetchPoint&), double* out_val) {
  if (healthy.empty()) return false;
  const auto& first = pts[healthy.front()];
  const auto& last = pts[healthy.back()];
  if (rows < first.rows) {
    // Rule (a): mean never falls as rows grow -> capped by first healthy point.
    *out_val = getter(first);
    return true;
  }
  if (rows > last.rows) {
    // Rule (b): mean per row never rises as rows grow -> linear ray from last.
    *out_val = getter(last) * (double(rows) / double(last.rows));
    return true;
  }
  for (size_t k = 0; k + 1 < healthy.size(); ++k) {
    const size_t loi = healthy[k];
    const size_t hii = healthy[k + 1];
    if (pts[loi].rows == rows) {
      *out_val = getter(pts[loi]);
      return true;
    }
    if (pts[hii].rows == rows) {
      *out_val = getter(pts[hii]);
      return true;
    }
    if (pts[loi].rows < rows && rows < pts[hii].rows) {
      const double bound_a = getter(pts[hii]);
      bool dropped = false;
      for (const auto& [a, b] : b_dropped) {
        if (a == loi && b == hii) {
          dropped = true;
          break;
        }
      }
      const double bound_b = dropped ? bound_a : getter(pts[loi]) * (double(rows) / double(pts[loi].rows));
      *out_val = std::min(bound_a, bound_b);
      return true;
    }
  }
  if (pts[healthy.front()].rows == rows) {
    *out_val = getter(pts[healthy.front()]);
    return true;
  }
  return false;
}

}  // namespace

const RefineFetchSource::Series* RefineFetchSource::find(int layer) const {
  for (const auto& s : series_) {
    if (s.layer == layer) return &s;
  }
  return nullptr;
}

bool RefineFetchSource::has_layer(int layer) const { return find(layer) != nullptr; }

RefineFetch RefineFetchSource::fetch(int layer, int rows, double bound_per_row) const {
  const double bound = (bound_per_row > 0.0 && std::isfinite(bound_per_row)) ? bound_per_row : 0.0;
  if (rows <= 0) return RefineFetch{0.0, 1.0, RefineFetchKind::physical_bound, 0};
  const Series* series = find(layer);
  if (!series) return RefineFetch{bound, 1.0, RefineFetchKind::physical_bound, 0};
  // Exact eligible measured width: its OWN measured mean, clipped only by
  // the bound, never overwritten by another width's mean.
  for (const auto& p : series->points) {
    if (p.rows == rows && p.sample_count >= 2) {
      const double f = std::min(std::max(0.0, p.fetched_per_row), bound);
      const double t = std::max(1.0, p.transfers);
      int units = 0;
      // Sample units behind the mean: recover from the point's accumulation.
      units = p.sample_count;
      return RefineFetch{f, t, RefineFetchKind::measured_mean, units};
    }
  }
  double mean_f = bound;
  double mean_t = 1.0;
  const bool used_f =
      interp_two_rule(series->points, series->f_healthy, series->f_b_dropped, rows, get_fetched, &mean_f);
  const bool used_t =
      interp_two_rule(series->points, series->t_healthy, series->t_b_dropped, rows, get_transfers, &mean_t);
  if (!used_f && !used_t) return RefineFetch{bound, 1.0, RefineFetchKind::physical_bound, 0};
  // Sample units behind an interpolated mean: the narrowest bracketing span.
  int units = 0;
  for (const auto& p : series->points) {
    if (p.sample_count >= 2) units = std::max(units, p.sample_count);
  }
  return RefineFetch{std::min(std::max(0.0, mean_f), bound), std::max(1.0, mean_t),
                     RefineFetchKind::measured_mean, units};
}

}  // namespace flyx::plan
