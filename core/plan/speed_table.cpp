// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/plan/speed_table.h"

#include <algorithm>
#include <cmath>

namespace flyx::plan {
namespace {

SpeedTableValue physics(double value, const char* scope) {
  SpeedTableValue t;
  t.value = value;
  t.counted_by = TimeCountedBy::physics_estimate;
  t.sample_count = 0;
  t.scope = scope ? scope : "";
  t.interpolated = false;
  return t;
}

SpeedTableValue unknown() { return SpeedTableValue{}; }

bool finite_positive(double v) { return std::isfinite(v) && v > 0; }

}  // namespace

double dtype_bytes(int32_t dtype) {
  switch (dtype) {
    case FLYX_DT_BF16:
    case FLYX_DT_F16:
      return 2.0;
    case FLYX_DT_F32:
    case FLYX_DT_I32:
    case FLYX_DT_U32:
      return 4.0;
    case FLYX_DT_F64:
    case FLYX_DT_I64:
      return 8.0;
    case FLYX_DT_U8:
    case FLYX_DT_F8E4M3:
      return 1.0;
    case FLYX_DT_NVFP4:
    case FLYX_DT_GGML_MXFP4:
      return 0.5625;  // 4.5 bits: 0.5 value bits plus amortized scales
    default:
      break;
  }
  if (dtype >= FLYX_DT_GGML_Q4_0 && dtype <= FLYX_DT_GGML_Q8_0) {
    const int32_t values = flyx_block_values(dtype);
    const int32_t bytes = flyx_block_bytes(dtype);
    if (values > 0 && bytes > 0) return double(bytes) / double(values);
  }
  if ((dtype >= FLYX_DT_GGML_Q2_K && dtype <= FLYX_DT_GGML_IQ4_XS) || dtype == FLYX_DT_GGML_NVFP4 ||
      dtype == FLYX_DT_GGML_Q2_0) {
    const int32_t values = flyx_block_values(dtype);
    const int32_t bytes = flyx_block_bytes(dtype);
    if (values > 0 && bytes > 0) return double(bytes) / double(values);
  }
  return 2.0;
}

SpeedTableValue PcieRates::at(bool h2d, bool pinned, double bytes, bool* interpolated) const {
  if (interpolated) *interpolated = false;
  const std::vector<Point>* lane = nullptr;
  if (h2d) {
    lane = pinned ? &h2d_pinned : &h2d_pageable;
  } else {
    lane = pinned ? &d2h_pinned : &d2h_pageable;
  }
  if (lane->empty() || !(std::isfinite(bytes) && bytes >= 0)) return unknown();
  // Exact point first (zero-byte copies match a zero point only).
  for (const auto& p : *lane) {
    if (p.bytes == bytes && finite_positive(p.rate.value)) {
      SpeedTableValue t = p.rate;
      t.interpolated = false;
      return t;
    }
  }
  if (bytes == 0) return unknown();
  // A single nominal point serves any size at its rate (labeled
  // interpolated where the size differs); measured lanes interpolate
  // between bracketing points only.
  std::vector<const Point*> finite;
  for (const auto& p : *lane) {
    if (finite_positive(p.rate.value) && std::isfinite(p.bytes) && p.bytes >= 0) finite.push_back(&p);
  }
  if (finite.empty()) return unknown();
  if (finite.size() == 1) {
    SpeedTableValue t = finite[0]->rate;
    t.interpolated = (bytes != finite[0]->bytes);
    if (interpolated) *interpolated = t.interpolated;
    return t;
  }
  const Point* lo = nullptr;
  const Point* hi = nullptr;
  for (const auto& p : *lane) {
    if (!finite_positive(p.rate.value) || !std::isfinite(p.bytes) || p.bytes < 0) continue;
    if (p.bytes < bytes && (!lo || p.bytes > lo->bytes)) lo = &p;
    if (p.bytes > bytes && (!hi || p.bytes < hi->bytes)) hi = &p;
  }
  if (lo && hi && hi->bytes > lo->bytes) {
    const double slope = (hi->rate.value - lo->rate.value) / (hi->bytes - lo->bytes);
    SpeedTableValue t;
    t.value = lo->rate.value + slope * (bytes - lo->bytes);
    if (!finite_positive(t.value)) return unknown();
    t.counted_by = lo->rate.counted_by == TimeCountedBy::measurement &&
                           hi->rate.counted_by == TimeCountedBy::measurement
                       ? TimeCountedBy::measurement
                       : TimeCountedBy::physics_estimate;
    t.sample_count = lo->rate.sample_count + hi->rate.sample_count;
    t.scope = lo->rate.scope;
    t.interpolated = true;
    if (interpolated) *interpolated = true;
    return t;
  }
  return unknown();
}

SpeedTable SpeedTable::nominal_estimate(const HardwareSpecs& hw) {
  SpeedTable s;
  s.version = 1;
  s.vram_bytes_per_ms = physics(hw.vram_bytes_per_ms, "device-nominal");
  s.ram_bytes_per_ms = physics(hw.ram_bytes_per_ms, "device-nominal");
  if (finite_positive(hw.gpu_flops_per_ms))
    s.gpu_flops_per_ms[hw.gpu_flops_dtype] = physics(hw.gpu_flops_per_ms, "device-nominal");
  if (finite_positive(hw.cpu_flops_per_ms) && hw.cpu_threads > 0) {
    // HardwareSpecs carries the per-thread rate: the single-thread entry
    // prices one expert's item, the scaled entry the whole pool.
    s.cpu_flops_per_ms[{hw.cpu_flops_dtype, 1}] = physics(hw.cpu_flops_per_ms, "device-nominal");
    if (hw.cpu_threads != 1)
      s.cpu_flops_per_ms[{hw.cpu_flops_dtype, hw.cpu_threads}] =
          physics(hw.cpu_flops_per_ms * double(hw.cpu_threads), "device-nominal");
  }
  // A nominal single rate serves every size on its lane; sized copies are
  // labeled interpolated where they differ from the anchor.
  if (finite_positive(hw.pcie_h2d_bytes_per_ms)) {
    PcieRates::Point anchor{1 << 20, physics(hw.pcie_h2d_bytes_per_ms, "device-nominal")};
    if (hw.pcie_pinned) {
      s.pcie_bytes_per_ms.h2d_pinned.push_back(anchor);
    } else {
      s.pcie_bytes_per_ms.h2d_pageable.push_back(anchor);
    }
  }
  if (finite_positive(hw.pcie_d2h_bytes_per_ms)) {
    PcieRates::Point anchor{1 << 20, physics(hw.pcie_d2h_bytes_per_ms, "device-nominal")};
    if (hw.pcie_pinned) {
      s.pcie_bytes_per_ms.d2h_pinned.push_back(anchor);
    } else {
      s.pcie_bytes_per_ms.d2h_pageable.push_back(anchor);
    }
  }
  s.disk_read_bytes_per_ms = physics(hw.disk_read_bytes_per_ms, "device-nominal");
  if (hw.copy_start_ms >= 0) {
    s.copy_start_ms = physics(hw.copy_start_ms, "given");
    s.copy_start_ms.counted_by = TimeCountedBy::physics_estimate;
  }
  if (hw.sync_ms >= 0) s.sync_ms = physics(hw.sync_ms, "given");
  if (hw.graph_capture_ms >= 0) s.graph_capture_ms = physics(hw.graph_capture_ms, "given");
  return s;
}

SpeedTableValue SpeedTable::gpu_flops(int32_t dtype) const {
  const auto it = gpu_flops_per_ms.find(dtype);
  if (it != gpu_flops_per_ms.end()) return it->second;
  return unknown();
}

SpeedTableValue SpeedTable::cpu_flops(int32_t dtype, int threads) const {
  const auto it = cpu_flops_per_ms.find({dtype, threads});
  if (it != cpu_flops_per_ms.end()) return it->second;
  // Fall back to the single-thread rate scaled linearly only where the table
  // measured it: PR1 tables hold the exact (dtype, threads) entry, so any
  // other key is unknown rather than scaled.
  return unknown();
}

}  // namespace flyx::plan

namespace flyx::interfaces {

ExpertRowCounts ExpertRowCounts::uniform_estimate(int layers, int n_experts, double rows, int top_k) {
  ExpertRowCounts out;
  out.rows_per_expert.assign(size_t(std::max(0, layers)),
                             std::vector<double>(size_t(std::max(0, n_experts)), 0.0));
  if (layers <= 0 || n_experts <= 0 || !(rows > 0) || top_k <= 0) return out;
  out.counted_by = interfaces::BytesCountedBy::estimate;
  const double per_expert = rows * double(top_k) / double(n_experts);
  for (auto& layer : out.rows_per_expert) std::fill(layer.begin(), layer.end(), per_expert);
  return out;
}

}  // namespace flyx::interfaces
