// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/plan/hardware_speeds.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>

#include "core/interfaces/hybrid_limits.h"
#include "flyx/backend_abi.h"
#include "flyx/cold_split.h"

namespace flyx::plan {

bool HardwareSpeeds::cold_cpu_executable(int physical_layer) const {
  if (physical_layer < 0 || size_t(physical_layer) >= cold_layer_caps.size()) return false;
  return (cold_layer_caps[size_t(physical_layer)] & FLYX_COLD_CAP_CPU_GATE_UP) != 0;
}

bool HardwareSpeeds::plans_no_cpu_work() const {
  return !cold_layer_caps.empty() && std::none_of(cold_layer_caps.begin(), cold_layer_caps.end(), [](uint32_t caps) {
    return caps & (FLYX_COLD_CAP_CPU_GATE_UP | FLYX_COLD_CAP_DENSE_MLP_CPU);
  });
}

bool HardwareSpeeds::cold_cpu_auto_eligible(int physical_layer) const {
  constexpr uint32_t kNeed = FLYX_COLD_CAP_CPU_GATE_UP | FLYX_COLD_CAP_CPU_WHOLE | FLYX_COLD_CAP_CPU_EXACT;
  if (!cpu_cold_bit_exact_with_gpu || physical_layer < 0 || size_t(physical_layer) >= cold_layer_caps.size()) {
    return false;
  }
  return (cold_layer_caps[size_t(physical_layer)] & kNeed) == kNeed;
}

double HardwareSpeeds::pass_expert_read_bytes_per_ms(const interfaces::ResourceStep& st) const {
  const double pass = pass_host_read_bytes_per_ms;
  if (!(pass > 0.0) || !(pass < mapped_read_bytes_per_ms()) || st.kind != interfaces::StepKind::layer ||
      st.rows <= FLYX_MAX_ROWS || st.physical_layer < 0 || size_t(st.physical_layer) >= cold_layer_caps.size() ||
      (cold_layer_caps[size_t(st.physical_layer)] & FLYX_COLD_CAP_PASS_GATHER) != 0) {
    return 0.0;
  }
  return pass;
}

double mapped_equivalent_host_read_bytes(const interfaces::ResourceManifest& manifest, const WalkResult& walk,
                                         const HardwareSpeeds& speeds) {
  const double mapped = speeds.mapped_read_bytes_per_ms();
  double bytes = 0.0;
  for (size_t s = 0; s < walk.steps.size(); ++s) {
    const StepWalk& sw = walk.steps[s];
    const double pass = speeds.pass_expert_read_bytes_per_ms(manifest.steps[s]);
    bytes += pass > 0.0 ? double(sw.host_read_bytes - sw.host_read_expert_bytes) +
                              double(sw.host_read_expert_bytes) * (mapped / pass)
                        : double(sw.host_read_bytes);
  }
  return bytes;
}

HardwareSpeeds HardwareSpeeds::conservative_defaults() {
  HardwareSpeeds sp;
  sp.pcie_h2d_bytes_per_ms = 50.0e6;
  sp.pcie_d2h_bytes_per_ms = 50.0e6;
  sp.stage_bytes_per_ms = 20.0e6;
  sp.decode_copy_bytes_per_ms = 25.0e6;
  sp.host_read_bytes_per_ms = 50.0e6;
  sp.gpu_hbm_bytes_per_ms = 600.0e6;
  sp.gpu_compute_flops_per_ms = 120.0e9;
  sp.gpu_launch_overhead_ms = 0.015;
  sp.kv_index_scan_overhead_ms = 0.05;
  for (size_t i = 0; i < kSpeedParamCount; ++i) sp.stamp_prior(SpeedParam(i));
  return sp;
}

double HardwareSpeeds::effective_host_ddr_bytes_per_ms() const {
  // Derived capacity estimate, not an explicit cap: the maximum DDR bytes/ms any single finite-positive
  // evidence window demonstrates. A contention-curve point sums its GPU+CPU reads (one joint window);
  // write-combined stage/decode-copy payloads cross DDR twice (read + write), so each counts x2; exclusive
  // H2D/D2H DMA counts x1. Evidence from different windows is never summed. Negative, non-finite, and
  // overflowing candidates are ignored; no valid evidence yields 0. Host-read/mapped rates are not
  // evidence here: they stay outside the priced ring model that consumes this estimate.
  double peak = 0.0;
  auto consider = [&peak](double rate, double multiplier) {
    if (!std::isfinite(rate) || !(rate > 0.0)) return;
    const double candidate = rate * multiplier;
    if (std::isfinite(candidate) && candidate > peak) peak = candidate;
  };
  for (const auto& pt : ddr_contention_curve) {
    if (!std::isfinite(pt.gpu_read_bytes_per_ms) || !std::isfinite(pt.cpu_read_bytes_per_ms) ||
        pt.gpu_read_bytes_per_ms < 0.0 || pt.cpu_read_bytes_per_ms < 0.0)
      continue;
    consider(pt.gpu_read_bytes_per_ms + pt.cpu_read_bytes_per_ms, 1.0);
  }
  consider(pcie_h2d_bytes_per_ms, 1.0);
  consider(pcie_d2h_bytes_per_ms, 1.0);
  consider(stage_bytes_per_ms, 2.0);
  consider(decode_copy_bytes_per_ms, 2.0);
  return peak;
}

double HardwareSpeeds::effective_flops_per_ms(int rows) const {
  if (!(gpu_compute_flops_per_ms > 0.0)) return 0.0;
  const int r = std::max(rows, 1);
  if (gemm_anchors.empty()) {
    // Smooth utilization ramp when only a peak/large-row compute anchor was probed.
    const double util = std::clamp(double(r) / (double(r) + 64.0), 0.05, 1.0);
    return gpu_compute_flops_per_ms * util;
  }
  if (r <= gemm_anchors.front().rows) return std::max(gemm_anchors.front().flops_per_ms, kMinRate);
  if (r >= gemm_anchors.back().rows) return std::max(gemm_anchors.back().flops_per_ms, kMinRate);
  for (size_t i = 1; i < gemm_anchors.size(); ++i) {
    if (r <= gemm_anchors[i].rows) {
      const auto& lo = gemm_anchors[i - 1];
      const auto& hi = gemm_anchors[i];
      if (hi.rows <= lo.rows) return std::max(hi.flops_per_ms, kMinRate);
      const double t = (std::log2(double(r)) - std::log2(double(lo.rows))) /
                       (std::log2(double(hi.rows)) - std::log2(double(lo.rows)));
      const double clamped_t = std::clamp(t, 0.0, 1.0);
      return std::max(lo.flops_per_ms * (1.0 - clamped_t) + hi.flops_per_ms * clamped_t, kMinRate);
    }
  }
  return std::max(gemm_anchors.back().flops_per_ms, kMinRate);
}

double HardwareSpeeds::price_step_compute_ms(const StepWorkEstimate& work, int rows) const {
  return step_compute_parts(work, rows).priced_ms;
}

PrefillStepSpeeds::StepParts HardwareSpeeds::step_compute_parts(const StepWorkEstimate& work, int rows) const {
  PrefillStepSpeeds::StepParts p;
  p.hbm_bytes_per_ms = std::max(gpu_hbm_bytes_per_ms, kMinRate);
  const double gemm_rate = std::max(effective_flops_per_ms(rows), kMinRate);
  const double attn_rate = (gpu_attn_flops_per_ms > 0.0) ? gpu_attn_flops_per_ms : gemm_rate;

  const double gemm_flops = std::max(0.0, work.compute_flops - work.attn_flops);
  p.gemm_compute_ms = gemm_flops / gemm_rate;
  p.attn_compute_ms = std::max(0.0, work.attn_flops) / std::max(attn_rate, kMinRate);
  p.kv_bytes = std::max(0.0, work.kv_read_bytes);
  p.weight_bytes = std::max(0.0, work.weight_read_bytes);
  p.act_bytes = std::max(0.0, work.act_bytes);

  p.floor_ms = std::max(0.0, gpu_launch_overhead_ms) * double(std::max(work.launch_count, 1));
  p.priced_ms = p.price_ms(0.0, 0.0);
  return p;
}

double HardwareSpeeds::mapped_read_bytes_per_ms() const {
  if (host_read_bytes_per_ms > 0.0) return host_read_bytes_per_ms;
  return pcie_h2d_bytes_per_ms > 0.0 ? pcie_h2d_bytes_per_ms * 0.95 : 0.0;
}

double HardwareSpeeds::staging_bytes_per_ms() const {
  if (stage_bytes_per_ms > 0.0) return stage_bytes_per_ms;
  return decode_copy_bytes_per_ms > 0.0 ? decode_copy_bytes_per_ms : conservative_defaults().stage_bytes_per_ms;
}

double HardwareSpeeds::copy_back_bytes_per_ms() const {
  return decode_copy_bytes_per_ms > 0.0 ? decode_copy_bytes_per_ms : staging_bytes_per_ms();
}

double HardwareSpeeds::price_host_read_ms(uint64_t read_in_place_bytes) const {
  if (read_in_place_bytes == 0) return 0.0;
  const double rate = mapped_read_bytes_per_ms();
  if (!(rate > 0.0)) return 0.0;
  return double(read_in_place_bytes) / rate;
}

namespace {

// The CPU's one-row read of weights in host memory (bytes/ms).
double host_compute_bytes_per_ms(const HardwareSpeeds& sp) {
  return sp.cpu_cold_bytes_per_ms > 0.0 ? sp.cpu_cold_bytes_per_ms : std::max(sp.stage_bytes_per_ms * 0.6, kMinRate);
}

// The rows' handoff over the link and the host's doorbell poll (none on a CPU backend).
double host_handoff_ms(const HardwareSpeeds& sp, uint64_t row_handoff_bytes) {
  const double xfer_ms =
      row_handoff_bytes > 0 ? double(row_handoff_bytes) / std::max(sp.pcie_h2d_bytes_per_ms, kMinRate) : 0.0;
  return xfer_ms + (sp.is_cpu_backend ? 0.0 : std::max(0.045, sp.gpu_launch_overhead_ms * 3.0));
}

}  // namespace

flyx_cold_split HardwareSpeeds::cold_split_costs(double bytes, double flops, int hidden) const {
  flyx_cold_split out{};
  const double gpu = mapped_read_bytes_per_ms(), cpu = host_compute_bytes_per_ms(*this);
  if (!(bytes > 0 && gpu > 0)) return out;
  auto ns = [](double ms) { return uint32_t(std::clamp(std::round(ms * 1e6), 0.0, double(UINT32_MAX))); };
  out.gpu_read_ns = ns(bytes / gpu);
  out.cpu_read_ns = ns(bytes / cpu);
  out.resident_ns = ns(bytes / std::max(1.0, gpu_hbm_bytes_per_ms));
  out.gpu_route_ns = ns(flops / std::max(1.0, effective_flops_per_ms(1)));
  if (cpu_cold_flops_per_ms > 0) out.cpu_route_ns = ns(flops / cpu_cold_flops_per_ms);
  out.wake_ns = ns(std::max(0.045, gpu_launch_overhead_ms * 3));
  out.serial_ns = ns(std::max(0.035, gpu_launch_overhead_ms * 5));
  out.row_transfer_ns = ns((hidden > 0 ? 4.0 * hidden : 4096.0) / std::max(1.0, pcie_h2d_bytes_per_ms));
  // A plan cannot change the worker count of an already running model. Price only its nearest measured point.
  int nearest = std::numeric_limits<int>::max();
  for (const auto& pt : ddr_contention_curve) {
    if (pt.cpu_threads <= 0 || !(pt.gpu_read_bytes_per_ms > 0 && pt.cpu_read_bytes_per_ms > 0)) continue;
    const int delta = std::abs(pt.cpu_threads - cold_worker_threads);
    if (delta >= nearest) continue;
    nearest = delta;
    out.shared_gpu_ns = ns(bytes / std::min(gpu, pt.gpu_read_bytes_per_ms));
    out.shared_cpu_ns = ns(bytes / std::min(cpu, pt.cpu_read_bytes_per_ms));
  }
  return out;
}

// Price the same integer choices as the device. Before routing we know only means. Distribute
// repeated rows evenly for this estimate; the device uses the actual sorted histogram instead.
double HardwareSpeeds::expected_split_ms(const flyx_cold_split& p, int rows, int top_k, double mean, double routes,
                                         double hot_ms, bool take_all) {
  const int total = rows * top_k;
  if (!(mean > 0) || !p.gpu_read_ns || !p.cpu_read_ns) return std::numeric_limits<double>::infinity();
  const auto price = [&](int n) {
    if (!n) return hot_ms + p.serial_ns * 1e-6;
    const int pairs = std::clamp(int(std::lround(n * routes / mean)), n, std::min(total, rows * n));
    const int hot_pairs = total - pairs;
    const int hot = std::min(hot_pairs, int(std::lround(hot_ms * 1e6 / std::max(1u, p.resident_ns))));
    int jobs[interfaces::kHybridMaxJobs]{};
    const int cap = std::min(n, int(std::size(jobs)));
    for (int j = 0; j < cap; ++j) jobs[j] = pairs / n + (j >= n - pairs % n);
    const int k = take_all ? cap : cold_split::choose(p, rows, hot, hot_pairs, n, pairs, jobs, cap);
    const int taken = std::accumulate(jobs, jobs + k, 0);
    // A published policy still launches the handoff kernels when this visit stays entirely on the GPU.
    return (cold_split::cost(p, rows, hot, hot_pairs, n, pairs, k, taken) + (k ? 0 : p.serial_ns)) * 1e-6;
  };
  // Interpolate the two adjacent integer counts. A clipped Poisson tail would
  // underprice the GPU even when every route is cold and zero jobs go to the CPU.
  const double bounded = std::min(mean, double(total));
  const int lo = int(bounded);
  return lo == bounded ? price(lo) : std::lerp(price(lo), price(lo + 1), bounded - lo);
}

std::vector<CpuWidthRate> dense_cpu_widths_of(const flyx_plan_facts& pf) {
  std::vector<CpuWidthRate> widths;
  for (int k = 0; k < FLYX_DENSE_CPU_WIDTHS && pf.dense_cpu_rows[k] > 0; ++k) {
    const int rows = pf.dense_cpu_rows[k];
    const double rate = pf.dense_cpu_read[k] / 1000.0;
    if (!(rate > kMinRate) || !std::isfinite(rate) || (widths.empty() ? rows != 1 : rows <= widths.back().rows))
      return {};
    // More rows never take less time: a width timed faster than a narrower one is taken at the narrower one's rate.
    widths.push_back({rows, widths.empty() ? rate : std::min(rate, widths.back().bytes_per_ms)});
  }
  if (widths.size() < 2) return {};
  return widths;
}

double HardwareSpeeds::price_host_compute_ms(uint64_t cold_weight_bytes, uint64_t row_handoff_bytes,
                                             double cold_flops) const {
  if (cold_weight_bytes == 0) return 0.0;
  const double bw_ms = double(cold_weight_bytes) / host_compute_bytes_per_ms(*this);
  const double flop_ms =
      (cold_flops > 0.0 && cpu_cold_flops_per_ms > kMinRate) ? (cold_flops / cpu_cold_flops_per_ms) : 0.0;
  return std::max(bw_ms, flop_ms) + host_handoff_ms(*this, row_handoff_bytes);
}

double HardwareSpeeds::price_dense_cpu_mlp_ms(uint64_t bytes, uint64_t row_handoff_bytes, int rows,
                                              double flops_per_row) const {
  const double r = double(std::max(rows, 1));
  if (dense_cpu_widths.empty() || bytes == 0) return price_host_compute_ms(bytes, row_handoff_bytes, r * flops_per_row);
  const std::vector<CpuWidthRate>& w = dense_cpu_widths;
  size_t hi = 1;
  while (hi + 1 < w.size() && double(w[hi].rows) < r) ++hi;
  const CpuWidthRate& a = w[hi - 1];
  const CpuWidthRate& b = w[hi];
  const double per_byte = std::lerp(1.0 / a.bytes_per_ms, 1.0 / b.bytes_per_ms, (r - a.rows) / double(b.rows - a.rows));
  const double one_row_ms = double(bytes) / host_compute_bytes_per_ms(*this);
  return one_row_ms * per_byte * w.front().bytes_per_ms + host_handoff_ms(*this, row_handoff_bytes);
}

double HardwareSpeeds::price_cold_read_ms(double hot_ms, double bytes, double experts) const {
  const double hot = std::max(0.0, hot_ms);
  if (!(bytes > 0.0)) return hot;
  const double mapped_rate = std::max(mapped_read_bytes_per_ms(), kMinRate);
  const double in_place = hot + bytes / mapped_rate;
  if (!(gather_overhead_ms > 0.0 && gather_save_per_cold_ms > 0.0)) return in_place;
  const double copy_rate = pcie_h2d_bytes_per_ms > kMinRate ? pcie_h2d_bytes_per_ms : mapped_rate;
  const double gathered = in_place + gather_overhead_ms - gather_save_per_cold_ms * std::max(0.0, experts);
  return std::min(in_place, std::max(hot + bytes / copy_rate, gathered));
}

TransitionTiming HardwareSpeeds::price_transition_components(const TransitionBytes& tr) const {
  TransitionTiming out;
  const double r_h2d = std::max(pcie_h2d_bytes_per_ms, kMinRate);
  const double r_d2h = std::max(pcie_d2h_bytes_per_ms > kMinRate ? pcie_d2h_bytes_per_ms : r_h2d, kMinRate);
  const double r_copy_raw =
      (decode_copy_bytes_per_ms > kMinRate) ? decode_copy_bytes_per_ms
                                            : ((stage_bytes_per_ms > kMinRate) ? stage_bytes_per_ms : r_h2d);
  if (tr.h2d_pageable_bytes > 0) {
    out.decode_copy_back_ms += double(tr.h2d_pageable_bytes) / std::min(r_copy_raw, r_h2d);
  }
  if (tr.h2d_pinned_bytes > 0) {
    out.decode_copy_back_ms += double(tr.h2d_pinned_bytes) / r_h2d;
  }
  if (tr.kv_reload_bytes > 0) {
    out.kv_reload_ms = double(tr.kv_reload_bytes) / r_h2d;
  }
  // A pageable D2H lands in a pinned bounce first, then the CPU copies it out: the slower of the two rates.
  out.d2h_ms = (tr.d2h_bytes > 0 ? double(tr.d2h_bytes) / r_d2h : 0.0) +
               (tr.d2h_pageable_bytes > 0 ? double(tr.d2h_pageable_bytes) / std::min(r_copy_raw, r_d2h) : 0.0);
  if (tr.vmm_granules > 0 && vmm.has_value() && vmm->valid()) {
    out.vmm_ms =
        double(tr.vmm_granules) * (vmm->map_ms_per_granule + vmm->unmap_ms_per_granule + vmm->access_ms_per_granule);
  }
  if (tr.stage_ring_alloc_bytes > 0 && host_pin_alloc_bytes_per_ms > kMinRate) {
    out.stage_ring_alloc_ms = double(tr.stage_ring_alloc_bytes) / host_pin_alloc_bytes_per_ms;
  }
  // H2D and D2H share no PCIe direction (full duplex), but every pageable byte, either way, crosses the one CPU copy.
  const uint64_t bounce_bytes = tr.h2d_pageable_bytes + tr.d2h_pageable_bytes;
  out.cpu_bounce_ms = bounce_bytes > 0 ? double(bounce_bytes) / r_copy_raw : 0.0;
  const double xfer_ms = std::max({out.decode_copy_back_ms + out.kv_reload_ms, out.d2h_ms, out.cpu_bounce_ms});
  out.total_ms = xfer_ms + out.vmm_ms + out.stage_ring_alloc_ms;
  return out;
}

double HardwareSpeeds::price_transition_ms(const TransitionBytes& tr) const {
  return price_transition_components(tr).total_ms;
}

double HardwareSpeeds::pcie_transfer_ms(uint64_t bytes, bool host_to_device, bool pinned) const {
  if (bytes == 0) return 0.0;
  const double pcie = host_to_device ? pcie_h2d_bytes_per_ms : pcie_d2h_bytes_per_ms;
  if (!(pcie > 0.0)) return 0.0;
  double ms = double(bytes) / pcie;
  if (!pinned && host_to_device && stage_bytes_per_ms > 0.0) ms = std::max(ms, double(bytes) / stage_bytes_per_ms);
  return ms;
}

}  // namespace flyx::plan
