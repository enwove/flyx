// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/plan/formula/compute.h"

#include <algorithm>
#include <cmath>
#include <limits>

namespace flyx::plan::formula {

namespace {

constexpr double kInf = std::numeric_limits<double>::infinity();

// Two knots this close in log2(rows) are one knot: a sample updates it instead of adding another.
constexpr double kKnotMergeLog2 = 0.25;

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

bool ComputeCalibrator::ingest(const ExecTelemetry& s, const std::vector<ComputeDevice>& devices) {
  if (s.device < 0 || size_t(s.device) >= devices.size()) return false;
  const ComputeDevice& d = devices[size_t(s.device)];
  const OpThroughput& t = d.op(s.op, s.dtype);
  if (s.mixed_window) {
    // Contention, not compute: kept apart as a slowdown ratio, never fitted into a curve.
    LeafWork w{s.op, s.dtype, s.flops, s.local_bytes, s.slice_rows, s.ctx_pos};
    const double predicted = leaf_compute_ms(d, w);
    if (predicted > 0.0 && std::isfinite(predicted) && s.measured_ms > 0.0) {
      const double ratio = s.measured_ms / predicted;
      mixed_slowdown_ = mixed_ ? (1.0 - alpha_) * mixed_slowdown_ + alpha_ * ratio : ratio;
      ++mixed_;
    }
    return false;
  }
  if (!(s.flops > 0.0)) return false;
  const double busy_ms = s.measured_ms - t.launch_ms;
  if (!(busy_ms > 0.0)) return false;
  // Memory-bound: the bytes term explains the time, the flops say nothing about the curve.
  const double mem_ms = d.mem_bw_bps > 0.0 ? s.local_bytes / d.mem_bw_bps * 1000.0 : 0.0;
  if (mem_ms >= busy_ms) return false;
  staged_.push_back({s.device, s.op, s.dtype, std::max(s.slice_rows, 1.0), s.flops / busy_ms});
  return true;
}

int ComputeCalibrator::commit(std::vector<ComputeDevice>& devices, bool hold_version) {
  if (hold_version) return 0;
  int applied = 0;
  std::vector<char> changed(devices.size(), 0);
  for (const Sample& s : staged_) {
    if (size_t(s.device) >= devices.size()) continue;
    OpThroughput& t = devices[size_t(s.device)].ops[int(s.op)][int(s.dtype)];
    if (!t.set) {
      // First sample of this bucket: start from what the fallback predicted, with its launch overhead.
      const OpThroughput& from = devices[size_t(s.device)].op(s.op, s.dtype);
      t = from;
      t.set = true;
    }
    auto& knots = t.rows_curve.knots;
    auto near = std::min_element(knots.begin(), knots.end(), [&](const auto& a, const auto& b) {
      return std::fabs(std::log2(a.first / s.rows)) < std::fabs(std::log2(b.first / s.rows));
    });
    if (near != knots.end() && std::fabs(std::log2(near->first / s.rows)) < kKnotMergeLog2) {
      near->second = (1.0 - alpha_) * near->second + alpha_ * s.flops_per_ms;
    } else {
      knots.emplace_back(s.rows, s.flops_per_ms);
      std::sort(knots.begin(), knots.end());
    }
    changed[size_t(s.device)] = 1;
    ++applied;
  }
  staged_.clear();
  for (size_t i = 0; i < devices.size(); ++i)
    if (changed[i]) ++devices[i].version;
  return applied;
}

}  // namespace flyx::plan::formula
