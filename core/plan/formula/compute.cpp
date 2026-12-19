// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/plan/formula/compute.h"

#include <algorithm>
#include <limits>

namespace flyx::plan::formula {

namespace {

constexpr double kInf = std::numeric_limits<double>::infinity();

}  // namespace

double PiecewiseLinear::at(double x, double empty_value) const {
  if (knots.empty()) return empty_value;
  if (x <= knots.front().first) return knots.front().second;
  if (x >= knots.back().first) return knots.back().second;
  auto hi = std::upper_bound(knots.begin(), knots.end(), x,
                             [](double v, const std::pair<double, double>& k) { return v < k.first; });
  auto lo = hi - 1;
  const double span = hi->first - lo->first;
  if (!(span > 0.0)) return lo->second;
  const double w = (x - lo->first) / span;
  return lo->second + w * (hi->second - lo->second);
}

double OpThroughput::flops_per_ms(double slice_rows, double ctx_pos) const {
  return rows_curve.at(slice_rows, 0.0) * ctx_factor.at(ctx_pos, 1.0);
}

const OpThroughput& ComputeDevice::op(OpKind kind, DtypeBucket dtype) const {
  const auto& row = ops[int(kind)];
  if (row[int(dtype)].set) return row[int(dtype)];
  if (row[int(DtypeBucket::kWide)].set) return row[int(DtypeBucket::kWide)];
  for (const OpThroughput& t : row)
    if (t.set) return t;
  return row[int(dtype)];
}

void ComputeDevice::set_flat(double flops_per_ms, double launch_ms) {
  for (auto& row : ops)
    for (OpThroughput& t : row) {
      t.set = true;
      t.rows_curve.knots = {{1.0, flops_per_ms}};
      t.ctx_factor.knots.clear();
      t.launch_ms = launch_ms;
    }
}

double leaf_compute_ms(const ComputeDevice& device, const LeafWork& work) {
  if (!(work.flops > 0.0) && !(work.local_bytes > 0.0)) return 0.0;
  const OpThroughput& t = device.op(work.op, work.dtype);
  double flops_ms = 0.0;
  if (work.flops > 0.0) {
    const double v = t.flops_per_ms(work.slice_rows, work.ctx_pos);
    flops_ms = v > 0.0 ? work.flops / v : kInf;
  }
  double mem_ms = 0.0;
  if (work.local_bytes > 0.0) mem_ms = device.mem_bw_bps > 0.0 ? work.local_bytes / device.mem_bw_bps * 1000.0 : kInf;
  return t.launch_ms + std::max(flops_ms, mem_ms);
}

}  // namespace flyx::plan::formula
