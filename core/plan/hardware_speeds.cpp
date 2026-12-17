// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/plan/hardware_speeds.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <iterator>
#include <limits>
#include <numeric>

#include "flyx/backend_abi.h"
#include "flyx/cold_split.h"

namespace flyx::plan {
namespace {

constexpr double kMinRate = 1e-6;
constexpr double kOnlineEwmaAlpha = 0.20;

double safe_rate(double bytes_or_flops, double ms) {
  if (!(bytes_or_flops > 0.0) || !(ms > 1e-6) || !std::isfinite(bytes_or_flops) || !std::isfinite(ms)) return 0.0;
  return bytes_or_flops / ms;
}

double blend_rate(double cur, double obs, double alpha) {
  if (!(obs > kMinRate) || !std::isfinite(obs)) return cur;
  if (!(cur > kMinRate) || !std::isfinite(cur)) return obs;
  // Robust Huber-bounded log-space update (P4): normal observations track with exact exponential step `alpha`,
  // while extreme single-step OS/WDDM outliers (>3x or <0.33x) have their per-sample step capped at +/-0.35 log-units
  // (~42% max shift per sample) so transient spikes cannot corrupt the speed table.
  const double log_ratio = std::log(obs / cur);
  constexpr double kHuberDelta = 0.65;
  const double huber_err =
      (std::fabs(log_ratio) <= kHuberDelta) ? log_ratio : std::copysign(kHuberDelta, log_ratio);
  const double step = std::clamp(alpha * huber_err, -0.35, 0.35);
  return std::max(cur * std::exp(step), kMinRate);
}

// Solves the n x n system a x = b in place (Gaussian elimination, partial pivoting).  False when a pivot vanishes.
template <size_t N>
bool solve_dense(std::array<std::array<double, N>, N> a, std::array<double, N> b, std::array<double, N>* x) {
  for (size_t c = 0; c < N; ++c) {
    size_t piv = c;
    for (size_t r = c + 1; r < N; ++r)
      if (std::fabs(a[r][c]) > std::fabs(a[piv][c])) piv = r;
    if (!(std::fabs(a[piv][c]) > 1e-300)) return false;
    std::swap(a[c], a[piv]);
    std::swap(b[c], b[piv]);
    for (size_t r = c + 1; r < N; ++r) {
      const double f = a[r][c] / a[c][c];
      if (f == 0.0) continue;
      for (size_t k = c; k < N; ++k) a[r][k] -= f * a[c][k];
      b[r] -= f * b[c];
    }
  }
  for (size_t c = N; c-- > 0;) {
    double s = b[c];
    for (size_t k = c + 1; k < N; ++k) s -= a[c][k] * (*x)[k];
    (*x)[c] = s / a[c][c];
    if (!std::isfinite((*x)[c])) return false;
  }
  return true;
}

}  // namespace

bool PredictionReconciler::observe(double predicted_ms, double actual_ms) {
  if (!(predicted_ms > 0.0) || !(actual_ms > 0.0) || !std::isfinite(predicted_ms) || !std::isfinite(actual_ms)) {
    return false;
  }
  constexpr double kMaxLogRatio = 1.3862943611198906;  // log 4: one stall moves the mean a bounded step
  const double r = std::clamp(std::log(actual_ms / predicted_ms), -kMaxLogRatio, kMaxLogRatio);
  ewma_log_ratio_ = since_reset_ == 0 ? r : ewma_log_ratio_ + kAlpha * (r - ewma_log_ratio_);
  ++since_reset_;
  ++reconciled_;
  return true;
}

double PredictionReconciler::ewma_rel_error() const {
  return since_reset_ == 0 ? 0.0 : std::expm1(ewma_log_ratio_);
}

bool PredictionReconciler::drift_detected() const {
  return since_reset_ >= kMinSamples && std::fabs(ewma_rel_error()) >= kDriftRelError;
}

namespace {

// One decode round's terms: the rates' bytes in GB (coefficients in ms per GB), then the constant.
constexpr double kBytesPerGb = 1.0e9;

// The prior coefficient of a rate: ms per GB at that rate (0 when it has none, so its ridge pulls to "free").
double prior_coefficient(double rate_bytes_per_ms) {
  return (rate_bytes_per_ms > kMinRate && std::isfinite(rate_bytes_per_ms)) ? kBytesPerGb / rate_bytes_per_ms : 0.0;
}

}  // namespace

DecodeRoundRegression::Fit DecodeRoundRegression::observe(const std::array<double, kRates>& bytes, double ms,
                                                          const std::array<double, kRates>& prior_rates) {
  bool ok = ms > 0.0 && std::isfinite(ms);
  for (double b : bytes) ok = ok && b >= 0.0 && std::isfinite(b);
  if (!ok) return fit(prior_rates);
  std::array<double, kTerms> x{};
  for (int j = 0; j < kRates; ++j) x[size_t(j)] = bytes[size_t(j)] / kBytesPerGb;
  x[kRates] = 1.0;

  // Huber on the relative residual against the fit so far: a round far off it (a stall, a preemption) still counts,
  // with a weight that keeps its pull bounded.
  double w = 1.0;
  if (n_eff_ >= kMinSamples) {
    const Fit cur = fit(prior_rates);
    double pred = cur.intercept_ms;
    for (int j = 0; j < kRates; ++j) {
      const double r = cur.rate_bytes_per_ms[size_t(j)];
      if (r > 0.0) pred += bytes[size_t(j)] / r;
    }
    if (pred > 0.0 && std::isfinite(pred)) {
      const double rel = std::fabs(ms - pred) / pred;
      if (rel > kHuberRel) w = kHuberRel / rel;
    }
  }
  const double keep = 1.0 - 1.0 / kWindow;
  for (size_t j = 0; j < size_t(kTerms); ++j) {
    for (size_t k = 0; k < size_t(kTerms); ++k) sxx_[j][k] = keep * sxx_[j][k] + w * x[j] * x[k];
    sxy_[j] = keep * sxy_[j] + w * x[j] * ms;
  }
  n_eff_ = keep * n_eff_ + w;
  return fit(prior_rates);
}

DecodeRoundRegression::Fit DecodeRoundRegression::fit(const std::array<double, kRates>& prior_rates) const {
  Fit out;
  out.n_eff = n_eff_;
  constexpr size_t T = size_t(kTerms);
  constexpr size_t kConst = size_t(kRates);
  std::array<double, T> theta0{};
  for (size_t j = 0; j < size_t(kRates); ++j) theta0[j] = prior_coefficient(prior_rates[j]);
  // A rate's feature is present once its mean square is above a byte's: a term never seen is held at its prior.
  std::array<bool, T> present{};
  std::array<double, T> mean_sq{};
  for (size_t j = 0; j < T; ++j) {
    mean_sq[j] = n_eff_ > 0.0 ? sxx_[j][j] / n_eff_ : 0.0;
    present[j] = j == kConst ? n_eff_ > 0.0 : mean_sq[j] > 1.0e-18;
  }

  // Ridge to the priors: (S + L) theta = s + L theta0, L kRidgeWeight samples of each term's mean square (the
  // constant's: of 1, pulled to 0).  Equilibrated to a unit diagonal before the solve.
  std::array<std::array<double, T>, T> a{};
  std::array<double, T> b{};
  for (size_t j = 0; j < T; ++j) {
    if (!present[j]) {
      a[j][j] = 1.0;
      b[j] = theta0[j];
      continue;
    }
    for (size_t k = 0; k < T; ++k)
      if (present[k]) a[j][k] = sxx_[j][k];
    const double ridge = kRidgeWeight * mean_sq[j];  // the constant's mean square is 1
    a[j][j] += ridge;
    b[j] = sxy_[j] + ridge * theta0[j];
  }
  std::array<double, T> d{};
  for (size_t j = 0; j < T; ++j) d[j] = std::sqrt(a[j][j]);
  for (size_t j = 0; j < T; ++j) {
    for (size_t k = 0; k < T; ++k) a[j][k] /= d[j] * d[k];
    b[j] /= d[j];
  }
  std::array<double, T> theta{};
  if (!solve_dense(a, b, &theta)) return out;  // nothing identified
  for (size_t j = 0; j < T; ++j) theta[j] /= d[j];
  out.intercept_ms = theta[kConst];
  for (size_t j = 0; j < size_t(kRates); ++j) {
    out.rate_bytes_per_ms[j] = (theta[j] > 0.0 && std::isfinite(theta[j])) ? kBytesPerGb / theta[j] : 0.0;
  }
  if (n_eff_ < kMinSamples) return out;

  // Identification: each present rate's standardized partial variance given the other present terms and the constant
  // (1 / the diagonal of the inverse standardized Gram matrix).  Its root is the rate's own coefficient of variation:
  // what of its feature no other term explains.
  for (size_t j = 0; j < size_t(kRates); ++j) {
    if (!present[j]) continue;
    std::array<std::array<double, T>, T> g{};
    std::array<double, T> e{};
    for (size_t r = 0; r < T; ++r) {
      for (size_t c = 0; c < T; ++c) {
        if (r == c) {
          g[r][c] = 1.0 + 1.0e-12;
        } else if (present[r] && present[c]) {
          g[r][c] = (sxx_[r][c] / n_eff_) / std::sqrt(mean_sq[r] * mean_sq[c]);  // the constant's mean square is 1
        }
      }
    }
    e[j] = 1.0;
    std::array<double, T> col{};
    if (!solve_dense(g, e, &col) || !(col[j] > 0.0)) continue;
    const double cv = std::sqrt(std::max(0.0, 1.0 / col[j] - 1.0e-12));
    out.partial_cv[j] = cv;
    out.identified[j] = cv >= kMinPartialCv && out.rate_bytes_per_ms[j] > 0.0;
  }
  return out;
}

double HardwareSpeeds::param_value(SpeedParam p) const {
  switch (p) {
    case SpeedParam::hbm: return gpu_hbm_bytes_per_ms;
    case SpeedParam::pcie_h2d: return pcie_h2d_bytes_per_ms;
    case SpeedParam::pcie_d2h: return pcie_d2h_bytes_per_ms;
    case SpeedParam::host_read: return host_read_bytes_per_ms;
    case SpeedParam::stage: return stage_bytes_per_ms;
    case SpeedParam::cpu_cold: return cpu_cold_bytes_per_ms;
    case SpeedParam::gpu_compute: return gpu_compute_flops_per_ms;
    case SpeedParam::count: break;
  }
  return 0.0;
}

double HardwareSpeeds::param_estimate(SpeedParam p) const {
  if (p == SpeedParam::host_read && fitted_host_read_bytes_per_ms > 0.0) return fitted_host_read_bytes_per_ms;
  if (p == SpeedParam::cpu_cold && fitted_cpu_cold_bytes_per_ms > 0.0) return fitted_cpu_cold_bytes_per_ms;
  return param_value(p);
}

double HardwareSpeeds::param_anchor(SpeedParam p) const {
  const double a = param_stamps[size_t(p)].anchor;
  return a > 0.0 ? a : param_value(p);
}

void HardwareSpeeds::stamp_probe(SpeedParam p) {
  ParamStamp& s = param_stamps[size_t(p)];
  s.source = ParamProvenance::kProbe;
  s.samples = 0;
  s.anchor = param_value(p);
  ++param_version;
}

void HardwareSpeeds::stamp_prior(SpeedParam p) {
  ParamStamp& s = param_stamps[size_t(p)];
  s.source = ParamProvenance::kPrior;
  s.samples = 0;
  s.anchor = param_value(p);
  ++param_version;
}

void HardwareSpeeds::stamp_observed(SpeedParam p) {
  ParamStamp& s = param_stamps[size_t(p)];
  if (!(s.anchor > 0.0)) s.anchor = param_value(p);  // a rate never stamped keeps its first value as its centre
  s.source = ParamProvenance::kObserved;
  ++s.samples;
  ++param_version;
}

ParamSnapshot HardwareSpeeds::snapshot() const {
  ParamSnapshot out;
  out.version = param_version;
  for (size_t i = 0; i < kSpeedParamCount; ++i) {
    const SpeedParam p = SpeedParam(i);
    out.params[i] = {param_estimate(p), param_stamps[i].source, param_stamps[i].samples};
  }
  return out;
}

bool HardwareSpeeds::cold_cpu_executable(int physical_layer) const {
  if (physical_layer < 0 || size_t(physical_layer) >= cold_layer_caps.size()) return false;
  return (cold_layer_caps[size_t(physical_layer)] & FLYX_COLD_CAP_CPU_GATE_UP) != 0;
}

bool HardwareSpeeds::cold_cpu_auto_eligible(int physical_layer) const {
  constexpr uint32_t kNeed = FLYX_COLD_CAP_CPU_GATE_UP | FLYX_COLD_CAP_CPU_WHOLE | FLYX_COLD_CAP_CPU_EXACT;
  if (!cpu_cold_bit_exact_with_gpu || physical_layer < 0 || size_t(physical_layer) >= cold_layer_caps.size()) {
    return false;
  }
  return (cold_layer_caps[size_t(physical_layer)] & kNeed) == kNeed;
}

HardwareSpeeds HardwareSpeeds::conservative_defaults() {
  HardwareSpeeds sp;
  sp.pcie_h2d_bytes_per_ms = 50.0e6;
  sp.pcie_d2h_bytes_per_ms = 50.0e6;
  sp.stage_bytes_per_ms = 20.0e6;
  sp.decode_copy_bytes_per_ms = 25.0e6;
  sp.host_read_bytes_per_ms = 50.0e6;
  sp.pcie_mapped_bytes_per_ms = 50.0e6;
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

double HardwareSpeeds::query_metric(interfaces::MetricId id) const {
  using interfaces::MetricId;
  switch (id) {
    case MetricId::kPcieH2dBpms: return pcie_h2d_bytes_per_ms;
    case MetricId::kPcieD2hBpms: return pcie_d2h_bytes_per_ms;
    case MetricId::kHostStage1tBpms: return stage_bytes_per_ms;
    case MetricId::kHostCopyMtBpms: return decode_copy_bytes_per_ms;
    case MetricId::kGpuHbmBpms: return gpu_hbm_bytes_per_ms;
    case MetricId::kGpuGemmFlopsPms: return gpu_compute_flops_per_ms;
    case MetricId::kGpuAttnFlopsPms: return gpu_attn_flops_per_ms;
    case MetricId::kGpuLaunchOvhMs: return gpu_launch_overhead_ms;
    case MetricId::kPcieMappedReadBpms: return pcie_mapped_bytes_per_ms > 0.0 ? pcie_mapped_bytes_per_ms : host_read_bytes_per_ms;
    case MetricId::kGpuGatherOvhMs: return gather_overhead_ms;
    case MetricId::kGpuGatherSavePerColdMs: return gather_save_per_cold_ms;
    case MetricId::kCpuColdBwBpms: return cpu_cold_bytes_per_ms;
    case MetricId::kCpuColdFlopsPms: return cpu_cold_flops_per_ms;
    case MetricId::kDdrContentionCurve: return double(ddr_contention_curve.size());
    case MetricId::kVmmGranuleCost: return vmm ? vmm->map_ms_per_granule : 0.0;
    case MetricId::kKvIndexScanOvhMs: return kv_index_scan_overhead_ms;
    case MetricId::kHostPinAllocBpms: return host_pin_alloc_bytes_per_ms;
    case MetricId::kCount: return 0.0;
  }
  return 0.0;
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

  // Attention (KV read + SDPA) runs sequentially before the MoE router; only GPU hot FFN/MoE overlaps CPU cold MoE.
  p.floor_ms = std::max(0.0, gpu_launch_overhead_ms) * double(std::max(work.launch_count, 1));
  if (work.cold_weight_bytes > 0.0) {
    // CPU cold experts overlap only with GPU hot FFN/MoE (never with Attention's preceding KV read).
    p.has_cpu_cold = true;
    p.cpu_cold_ms = price_host_compute_ms(uint64_t(std::ceil(work.cold_weight_bytes)),
                                          uint64_t(std::ceil(std::max(0.0, work.row_handoff_bytes))),
                                          std::max(0.0, work.cold_flops));
  }
  p.priced_ms = p.price_ms(0.0, 0.0);
  return p;
}

double HardwareSpeeds::mapped_read_bytes_per_ms() const {
  return (pcie_mapped_bytes_per_ms > 0.0)
             ? pcie_mapped_bytes_per_ms
             : ((host_read_bytes_per_ms > 0.0) ? host_read_bytes_per_ms : pcie_h2d_bytes_per_ms);
}

double HardwareSpeeds::price_host_read_ms(uint64_t read_in_place_bytes) const {
  if (read_in_place_bytes == 0) return 0.0;
  const double rate = mapped_read_bytes_per_ms();
  if (!(rate > 0.0)) return 0.0;
  return double(read_in_place_bytes) / rate;
}

flyx_cold_split HardwareSpeeds::cold_split_costs(double bytes, double flops, int hidden) const {
  flyx_cold_split out{};
  const double gpu = host_read_bytes_per_ms > 0 ? host_read_bytes_per_ms : mapped_read_bytes_per_ms();
  if (!(bytes > 0 && gpu > 0 && cpu_cold_bytes_per_ms > 0)) return out;
  auto ns = [](double ms) { return uint32_t(std::clamp(std::round(ms * 1e6), 0.0, double(UINT32_MAX))); };
  out.gpu_read_ns = ns(bytes / gpu);
  out.cpu_read_ns = ns(bytes / cpu_cold_bytes_per_ms);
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
    out.shared_cpu_ns = ns(bytes / std::min(cpu_cold_bytes_per_ms, pt.cpu_read_bytes_per_ms));
  }
  return out;
}

// Price the same integer choices as the device. Before routing we know only means. Distribute
// repeated rows evenly for this estimate; the device uses the actual sorted histogram instead.
double HardwareSpeeds::expected_split_ms(const flyx_cold_split& p, int rows, int top_k, double mean, double routes, double hot_ms) {
  const int total = rows * top_k;
  if (!(mean > 0) || !p.gpu_read_ns || !p.cpu_read_ns) return std::numeric_limits<double>::infinity();
  const auto price = [&](int n) {
    if (!n) return hot_ms + p.serial_ns * 1e-6;
    const int pairs = std::clamp(int(std::lround(n * routes / mean)), n, std::min(total, rows * n));
    const int hot_pairs = total - pairs;
    const int hot = std::min(hot_pairs, int(std::lround(hot_ms * 1e6 / std::max(1u, p.resident_ns))));
    int jobs[8]{};
    const int cap = std::min(n, 8);
    for (int j = 0; j < cap; ++j) jobs[j] = pairs / n + (j >= n - pairs % n);
    const int k = cold_split::choose(p, rows, hot, hot_pairs, n, pairs, jobs, cap);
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

double HardwareSpeeds::price_host_compute_ms(uint64_t cold_weight_bytes, uint64_t row_handoff_bytes,
                                             double cold_flops) const {
  if (cold_weight_bytes == 0) return 0.0;
  const double cpu_rate = (cpu_cold_bytes_per_ms > 0.0) ? cpu_cold_bytes_per_ms
                                                        : std::max(stage_bytes_per_ms * 0.6, kMinRate);
  const double xfer_rate = std::max(pcie_h2d_bytes_per_ms, kMinRate);
  const double bw_ms = double(cold_weight_bytes) / cpu_rate;
  const double flop_ms =
      (cold_flops > 0.0 && cpu_cold_flops_per_ms > kMinRate) ? (cold_flops / cpu_cold_flops_per_ms) : 0.0;
  const double handoff_xfer_ms = (row_handoff_bytes > 0) ? (double(row_handoff_bytes) / xfer_rate) : 0.0;
  // Host doorbell poll + activation handoff floor (0 on pure CPU backend).
  const double wake_floor_ms = is_cpu_backend ? 0.0 : std::max(0.045, gpu_launch_overhead_ms * 3.0);
  return std::max(bw_ms, flop_ms) + handoff_xfer_ms + wake_floor_ms;
}

ColdMoeCost HardwareSpeeds::price_cold_moe_ms(int /*rows*/, double hot_gpu_ms, double cold_distinct_bytes,
                                              double cold_flops, double expected_cold_experts,
                                              uint64_t row_handoff_bytes, bool allow_cpu_compute,
                                              bool force_cpu_compute) const {
  ColdMoeCost out;
  const double hot = std::max(0.0, hot_gpu_ms);
  const double B = std::max(0.0, cold_distinct_bytes);
  const double F = std::max(0.0, cold_flops);
  if (B <= 0.0) {
    out.best = ColdStrategy::gpu_mapped;
    out.best_ms = out.gpu_mapped_ms = out.gpu_gather_ms = out.cpu_overlap_ms = out.hybrid_split_ms = hot;
    return out;
  }

  // Strategy B1: GPU zero-copy mapped read over PCIe (prefer live MoE kernel host_read rate over generic bulk probe).
  const double v_map = (host_read_bytes_per_ms > kMinRate)
                           ? host_read_bytes_per_ms
                           : ((pcie_mapped_bytes_per_ms > kMinRate) ? pcie_mapped_bytes_per_ms
                                                                    : std::max(pcie_h2d_bytes_per_ms, kMinRate));
  const double v_h2d = std::max(pcie_h2d_bytes_per_ms > kMinRate ? pcie_h2d_bytes_per_ms : v_map, kMinRate);
  out.gpu_mapped_ms = hot + B / v_map;

  // Strategy B2: Side-stream H2D gather into scratch + resident GEMM (only when live probe measured net savings).
  if (gather_overhead_ms > 0.0 && gather_save_per_cold_ms > 0.0) {
    const double raw_gather =
        out.gpu_mapped_ms + gather_overhead_ms - gather_save_per_cold_ms * std::max(0.0, expected_cold_experts);
    out.gpu_gather_ms = std::max(hot + B / v_h2d, raw_gather);
  } else {
    out.gpu_gather_ms = std::numeric_limits<double>::infinity();
  }

  // Serial GPU-stream kernels required around every hybrid visit (hybrid_publish before hot; hybrid_wait,
  // hybrid_finish_gu, hybrid_stage_q8_late, hybrid_finish_dn, moe_sum_slots after hot) cannot hide behind hot_gpu_ms.
  const double serial_hybrid_gpu_ms = is_cpu_backend ? 0.0 : std::max(0.035, gpu_launch_overhead_ms * 5.0);

  // Strategy A: Post-router CPU cold overlap (Gate 4: auto requires cpu_cold_bit_exact_with_gpu).
  // Evaluate exact discrete Poisson expectation over routed cold experts c = 0..16 whenever E[c] < 12,
  // because max(hot, t_cpu(c)) is convex (Jensen's inequality otherwise underestimates c>=1 CPU stalls
  // and misses the serial_hybrid_gpu_ms tax paid on c=0 visits).
  const bool cpu_eligible = force_cpu_compute || (allow_cpu_compute && cpu_cold_bit_exact_with_gpu);
  if (cpu_eligible && (cpu_cold_bytes_per_ms > kMinRate || force_cpu_compute)) {
    constexpr int kMaxHybridCpuJobs = 8;  // kHybridMaxJobs in hybrid_mailbox.h
    const double lambda = expected_cold_experts;
    if (lambda > 0.0 && lambda < 12.0) {
      const double b1 = B / lambda;
      const double f1 = F / lambda;
      double exp_ms = 0.0;
      double p_c = std::exp(-lambda);
      double p_sum = 0.0;
      constexpr int kPoissonMax = 16;
      for (int c = 0; c <= kPoissonMax; ++c) {
        const double prob = (c < kPoissonMax) ? p_c : std::max(0.0, 1.0 - p_sum);
        p_sum += prob;
        if (prob > 0.0) {
          if (c == 0) {
            exp_ms += prob * (hot + serial_hybrid_gpu_ms);
          } else {
            const int k_cpu = std::min(c, kMaxHybridCpuJobs);
            const int k_gpu = c - k_cpu;
            const double t_cpu_c =
                price_host_compute_ms(uint64_t(std::ceil(double(k_cpu) * b1)), row_handoff_bytes, double(k_cpu) * f1);
            const double t_gpu_c = hot + (double(k_gpu) * b1) / v_map;
            exp_ms += prob * (std::max(t_gpu_c, t_cpu_c) + serial_hybrid_gpu_ms);
          }
        }
        p_c *= lambda / double(c + 1);
      }
      out.cpu_overlap_ms = exp_ms;
    } else {
      const double t_cpu = price_host_compute_ms(uint64_t(std::ceil(B)), row_handoff_bytes, F);
      out.cpu_overlap_ms = std::max(hot, t_cpu) + serial_hybrid_gpu_ms;
    }
  } else {
    out.cpu_overlap_ms = std::numeric_limits<double>::infinity();
  }

  // Strategy C (M4): Concurrent CPU + GPU split over shared host DDR contention curve.
  // Only physically realizable when >= 2 discrete cold experts are expected (1 expert cannot split across GPU & CPU).
  out.hybrid_split_ms = std::numeric_limits<double>::infinity();
  if (cpu_eligible && !ddr_contention_curve.empty() && expected_cold_experts >= 1.5) {
    const double xfer_rate = std::max(pcie_h2d_bytes_per_ms, kMinRate);
    const double wake_floor = is_cpu_backend ? 0.0 : std::max(0.045, gpu_launch_overhead_ms * 3.0);
    const double handoff_base = (row_handoff_bytes > 0 ? double(row_handoff_bytes) / xfer_rate : 0.0) + wake_floor;
    for (const auto& pt : ddr_contention_curve) {
      if (pt.cpu_threads <= 0 || !(pt.gpu_read_bytes_per_ms > kMinRate) || !(pt.cpu_read_bytes_per_ms > kMinRate))
        continue;
      const double vg = pt.gpu_read_bytes_per_ms;
      const double vc_eff =
          (cpu_cold_bytes_per_ms > kMinRate) ? std::min(pt.cpu_read_bytes_per_ms, cpu_cold_bytes_per_ms)
                                             : pt.cpu_read_bytes_per_ms;
      const double t_gpu_full = B / vg;
      const double t_cpu_work_full =
          std::max(B / std::max(vc_eff, kMinRate),
                   (F > 0.0 && cpu_cold_flops_per_ms > kMinRate) ? (F / cpu_cold_flops_per_ms) : 0.0);
      // Solve hot + (1 - a) * t_gpu_full == a * t_cpu_work_full + handoff_base for a in (0, 1).
      const double denom = t_gpu_full + t_cpu_work_full;
      if (!(denom > kMinRate)) continue;
      const double alpha = std::clamp((hot + t_gpu_full - handoff_base) / denom, 0.05, 0.95);
      const double t_g = hot + (1.0 - alpha) * t_gpu_full;
      const double t_c = alpha * t_cpu_work_full + handoff_base;
      const double t_split = std::max(t_g, t_c) + serial_hybrid_gpu_ms;
      out.hybrid_split_ms = std::min(out.hybrid_split_ms, t_split);
    }
  }

  if (force_cpu_compute) {
    out.best = ColdStrategy::cpu_overlap;
    out.best_ms = out.cpu_overlap_ms;
    return out;
  }
  out.best = ColdStrategy::gpu_mapped;
  out.best_ms = out.gpu_mapped_ms;
  if (out.gpu_gather_ms < out.best_ms) {
    out.best = ColdStrategy::gpu_gather;
    out.best_ms = out.gpu_gather_ms;
  }
  if (out.cpu_overlap_ms < out.best_ms) {
    out.best = ColdStrategy::cpu_overlap;
    out.best_ms = out.cpu_overlap_ms;
  }
  if (out.hybrid_split_ms < out.best_ms) {
    out.best = ColdStrategy::hybrid_split;
    out.best_ms = out.hybrid_split_ms;
  }
  return out;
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
  const double cpu_bounce_ms = bounce_bytes > 0 ? double(bounce_bytes) / r_copy_raw : 0.0;
  const double xfer_ms = std::max({out.decode_copy_back_ms + out.kv_reload_ms, out.d2h_ms, cpu_bounce_ms});
  out.total_ms = xfer_ms + out.vmm_ms + out.stage_ring_alloc_ms;
  return out;
}

double HardwareSpeeds::price_transition_ms(const TransitionBytes& tr) const {
  return price_transition_components(tr).total_ms;
}

namespace {

constexpr int kWideCalibrationRows = 512;  // a pass this wide rescales the GEMM curve; a narrower one refines an anchor
// The most of a compute window held at current rates (attention at its rate, memory-bound bytes at HBM) when GEMM is
// fitted from the rest.  Past it the held parts' own errors would dominate: GEMM and attention are not separable from
// that window, and it fits neither.
constexpr double kMaxHeldShare = 0.25;
constexpr double kVersionDrift = 0.15;
constexpr size_t kMaxGemmAnchors = 16;

bool rate_drifted(double cur, double anchor) {
  return cur > 0.0 && anchor > 0.0 && std::abs(cur - anchor) / anchor >= kVersionDrift;
}

// The price `rows` had when plans were last versioned: kept the first time each anchor width is seen.
void note_version_price(std::vector<ComputeAnchor>* snap, int rows, double flops_per_ms) {
  for (const auto& s : *snap) {
    if (s.rows == rows) return;
  }
  snap->push_back({rows, flops_per_ms});
}

bool anchors_drifted(const std::vector<ComputeAnchor>& cur, const std::vector<ComputeAnchor>& snap) {
  for (const auto& a : cur) {
    for (const auto& s : snap) {
      if (s.rows == a.rows && rate_drifted(a.flops_per_ms, s.flops_per_ms)) return true;
    }
  }
  return false;
}

}  // namespace

bool HardwareSpeeds::ingest(const ExecutionMetrics& m, bool allow_version_bump) {
  // Version anchors not yet set take the rates before this sample, so the sample's own change counts as drift.
  auto seed = [](double cur, double* anchor) {
    if (!(*anchor > 0.0)) *anchor = cur;
  };
  seed(pcie_h2d_bytes_per_ms, &version_anchor_h2d);
  seed(pcie_d2h_bytes_per_ms, &version_anchor_d2h);
  seed(stage_bytes_per_ms, &version_anchor_stage);
  seed(gpu_hbm_bytes_per_ms, &version_anchor_hbm);
  seed(gpu_compute_flops_per_ms, &version_anchor_compute);
  for (const auto& a : gemm_anchors) note_version_price(&version_anchor_gemm, a.rows, a.flops_per_ms);

  // The plan's price against the measured time: reconciled whatever else the window identifies (it moves no price).
  if (m.predicted_ms > 0.0 && m.actual_ms > 0.0) {
    (m.is_decode_round ? decode_reconciler : prefill_reconciler).observe(m.predicted_ms, m.actual_ms);
  }

  // A sample revises prices only where a fit moved what pricing reads (a blend landing where it started moved
  // nothing), and once per window however many of its fits did.
  bool updated = false;
  auto refit = [&](double* rate, double next, SpeedParam p) {
    if (next != *rate) {
      *rate = next;
      updated = true;
      stamp_observed(p);
    }
  };
  // A fitted rate the decode layout key reads live (host_read, cpu_cold) moves its estimate, which the live rate takes
  // at the next version bump: no price moves now.
  bool fitted_moved = false;
  auto refit_fitted = [&](double* fitted, double live, double target, SpeedParam p) {
    const double base = *fitted > 0.0 ? *fitted : live;
    const double next = blend_rate(base, target, kOnlineEwmaAlpha);
    if (next != *fitted) {
      *fitted = next;
      fitted_moved = true;
      stamp_observed(p);
    }
  };
  // An observed rate stays within [kObservedFloor, kObservedCeil] of the prior or probe it is anchored to.
  auto sane = [&](double obs, SpeedParam p) {
    const double anchor = param_anchor(p);
    return anchor > kMinRate ? std::clamp(obs, anchor * kObservedFloor, anchor * kObservedCeil) : obs;
  };
  // Copies: H2D/D2H only from a window where no staging shared host DDR with them and no kernel's mapped reads shared
  // the link (or, for D2H, the host DDR the reads stream from: the window's copies stay unidentified beside them);
  // staging only from its pipeline's exclusive wall window.
  const bool link_alone = m.stage_bytes == 0 && !m.host_in_kernels;
  if (link_alone && m.h2d_bytes >= (1ull << 20) && m.h2d_ms > 0.05) {
    const double obs = safe_rate(double(m.h2d_bytes), m.h2d_ms);
    if (obs > 0.0) {
      refit(&pcie_h2d_bytes_per_ms, blend_rate(pcie_h2d_bytes_per_ms, obs, kOnlineEwmaAlpha), SpeedParam::pcie_h2d);
    }
  }
  if (link_alone && m.d2h_bytes >= (1ull << 20) && m.d2h_ms > 0.05) {
    const double obs = safe_rate(double(m.d2h_bytes), m.d2h_ms);
    if (obs > 0.0) {
      refit(&pcie_d2h_bytes_per_ms, blend_rate(pcie_d2h_bytes_per_ms, obs, kOnlineEwmaAlpha), SpeedParam::pcie_d2h);
    }
  }
  if (m.stage_exclusive && m.stage_bytes >= (1ull << 20) && m.stage_ms > 0.05) {
    const double obs = safe_rate(double(m.stage_bytes), m.stage_ms);
    if (obs > 0.0) refit(&stage_bytes_per_ms, blend_rate(stage_bytes_per_ms, obs, kOnlineEwmaAlpha), SpeedParam::stage);
  }

  if (m.is_decode_round && m.decode_features) {
    // The round regression (DecodeRoundRegression): every sampled round, wherever it read its bytes, adds a row; a
    // rate moves only once its feature identifies it, toward its fitted value held within its anchor's bounds.
    const std::array<double, DecodeRoundRegression::kRates> priors = {
        param_anchor(SpeedParam::hbm), param_anchor(SpeedParam::host_read), param_anchor(SpeedParam::cpu_cold)};
    const DecodeRoundRegression::Fit fit =
        decode_regression.observe({m.hbm_bytes, m.host_read_bytes, m.cpu_cold_bytes}, m.compute_ms, priors);
    ++decode_regression_samples;
    if (fit.identified[0]) {
      const double target = sane(fit.rate_bytes_per_ms[0], SpeedParam::hbm);
      refit(&gpu_hbm_bytes_per_ms, blend_rate(gpu_hbm_bytes_per_ms, target, kOnlineEwmaAlpha), SpeedParam::hbm);
    }
    if (fit.identified[1]) {
      refit_fitted(&fitted_host_read_bytes_per_ms, host_read_bytes_per_ms,
                   sane(fit.rate_bytes_per_ms[1], SpeedParam::host_read), SpeedParam::host_read);
    }
    if (fit.identified[2]) {
      refit_fitted(&fitted_cpu_cold_bytes_per_ms, cpu_cold_bytes_per_ms,
                   sane(fit.rate_bytes_per_ms[2], SpeedParam::cpu_cold), SpeedParam::cpu_cold);
    }
  } else if (m.is_decode_round) {
    // A producer without features: bytes only for a plain round with weights and K/V all on the device.
    if (!m.host_in_kernels && m.total_weight_bytes > 0.0 && m.compute_ms > 0.1 && m.rows > 0) {
      const double obs_bw = safe_rate(m.total_weight_bytes, m.compute_ms);
      if (obs_bw > 0.0) {
        refit(&gpu_hbm_bytes_per_ms, blend_rate(gpu_hbm_bytes_per_ms, obs_bw, kOnlineEwmaAlpha), SpeedParam::hbm);
      }
    }
  } else if (m.compute_events && m.host_in_kernels && !m.cpu_in_kernels && m.host_read_bytes >= double(1ull << 20) &&
             m.compute_ms > 0.1 && m.rows > 0 && m.total_flops >= 0.0 && std::isfinite(m.total_flops) &&
             std::isfinite(m.compute_ms) && std::isfinite(m.host_read_bytes)) {
    // Mapped reads inside the window and nothing on the CPU: the reads' rate from what is left once the window's GEMM,
    // attention and memory-bound bytes are held at their current prices, fitted only where the held part is at most
    // kMaxHeldShare of the window.  A kernel's reads overlap its arithmetic, so the serial split understates the reads'
    // time by at most the held part: the fit is at most 1 / (1 - kMaxHeldShare) of the window's whole-window rate.
    const double attn = std::clamp(m.attn_flops, 0.0, m.total_flops);
    const double gemm = m.total_flops - attn;
    const bool has_tail = m.tail_rows > 0 && m.tail_rows < m.rows;
    const double tail = has_tail ? std::clamp(m.tail_flops, 0.0, gemm) : 0.0;
    const double gemm_rate = std::max(effective_flops_per_ms(m.rows), kMinRate);
    const double attn_rate = (gpu_attn_flops_per_ms > kMinRate) ? gpu_attn_flops_per_ms : gemm_rate;
    const double held_ms = (gemm - tail) / gemm_rate +
                           (tail > 0.0 ? tail / std::max(effective_flops_per_ms(m.tail_rows), kMinRate) : 0.0) +
                           attn / std::max(attn_rate, kMinRate) +
                           std::max(0.0, m.held_hbm_bytes) / std::max(gpu_hbm_bytes_per_ms, kMinRate);
    if (held_ms <= kMaxHeldShare * m.compute_ms) {
      const double obs = safe_rate(m.host_read_bytes, m.compute_ms - held_ms);
      if (obs > 0.0) {
        refit_fitted(&fitted_host_read_bytes_per_ms, host_read_bytes_per_ms, sane(obs, SpeedParam::host_read),
                     SpeedParam::host_read);
      }
    }
  } else if (m.compute_events && !m.host_in_kernels && m.compute_ms > 0.1 && m.rows > 0 && m.total_flops > 0.0 &&
             std::isfinite(m.total_flops) && std::isfinite(m.compute_ms)) {
    // GEMM is fitted from what is left of the window once its other work is held at its current price: attention
    // (never rescaled by a GEMM sample) and memory-bound reads.  A narrower last slice is priced at its own width.
    const double attn = std::clamp(m.attn_flops, 0.0, m.total_flops);
    const double gemm = m.total_flops - attn;
    const bool has_tail = m.tail_rows > 0 && m.tail_rows < m.rows;
    const double tail = has_tail ? std::clamp(m.tail_flops, 0.0, gemm) : 0.0;
    const double gemm_rate = effective_flops_per_ms(m.rows);
    const double attn_rate = (gpu_attn_flops_per_ms > kMinRate) ? gpu_attn_flops_per_ms : gemm_rate;  // as priced
    const double held_ms = (attn > 0.0 ? attn / std::max(attn_rate, kMinRate) : 0.0) +
                           std::max(0.0, m.held_hbm_bytes) / std::max(gpu_hbm_bytes_per_ms, kMinRate);
    const double gemm_ms = m.compute_ms - held_ms;
    const double priced_gemm_ms =
        (gemm - tail) / std::max(gemm_rate, kMinRate) +
        (tail > 0.0 ? tail / std::max(effective_flops_per_ms(m.tail_rows), kMinRate) : 0.0);
    // > 1: the GEMM curve is faster than it is priced.
    const double scale = (gemm > 0.0 && gemm_rate > kMinRate && held_ms <= kMaxHeldShare * m.compute_ms)
                             ? priced_gemm_ms / gemm_ms
                             : 0.0;
    if (scale > 0.0 && std::isfinite(scale)) {
      if (m.rows >= kWideCalibrationRows) {
        // Converge briskly on the first real wide pass (replacing the heuristic seed), then gentle Huber-bounded EWMA
        // so transient jitter never whipsaws the curve, which is rescaled as a whole (its shape is the probe's).
        const double old_compute = gpu_compute_flops_per_ms;
        const double implied_peak = old_compute * scale;
        const double alpha = (online_wide_samples == 0) ? 0.55 : kOnlineEwmaAlpha;
        const double new_compute =
            (online_wide_samples == 0)
                ? std::max(old_compute * (1.0 - alpha) +
                               std::clamp(implied_peak, old_compute * 0.25, old_compute * 4.0) * alpha,
                           kMinRate)
                : std::max(blend_rate(old_compute, implied_peak, alpha), kMinRate);
        refit(&gpu_compute_flops_per_ms, new_compute, SpeedParam::gpu_compute);
        const double ratio = new_compute / old_compute;
        for (auto& a : gemm_anchors) {
          const double next = std::max(a.flops_per_ms * ratio, kMinRate);
          if (next != a.flops_per_ms) {
            a.flops_per_ms = next;
            updated = true;
          }
        }
        ++online_wide_samples;  // a wide pass seen, whether or not it moved the curve
      } else if (!has_tail) {
        // Narrow pass: refine the anchor at its width.  A new anchor only inside the measured curve: past the widest
        // anchor effective_flops_per_ms holds the last one flat, so a lone narrow point would price every wider pass.
        const double obs = gemm / gemm_ms;
        size_t i = 0;  // gemm_anchors is sorted by rows
        while (i < gemm_anchors.size() && gemm_anchors[i].rows < m.rows) ++i;
        bool touched = false, inserted = false;
        double before = 0.0;  // an existing anchor's rate before the sample
        if (i < gemm_anchors.size() && gemm_anchors[i].rows == m.rows) {
          before = gemm_anchors[i].flops_per_ms;
          gemm_anchors[i].flops_per_ms = blend_rate(before, obs, kOnlineEwmaAlpha);
          touched = true;
        } else if (i < gemm_anchors.size() && gemm_anchors.size() < kMaxGemmAnchors) {  // a wider anchor exists
          // From the width's interpolated price, Huber-bounded like any update: one outlier cannot set a new point.
          note_version_price(&version_anchor_gemm, m.rows, gemm_rate);
          gemm_anchors.insert(gemm_anchors.begin() + std::ptrdiff_t(i),
                              ComputeAnchor{m.rows, blend_rate(gemm_rate, obs, kOnlineEwmaAlpha)});
          touched = inserted = true;
        }
        if (touched) {
          // Keep the curve monotone in rows (effective_flops_per_ms's contract): between its neighbours' rates.
          const double lo = (i > 0) ? gemm_anchors[i - 1].flops_per_ms : kMinRate;
          const double hi = (i + 1 < gemm_anchors.size()) ? gemm_anchors[i + 1].flops_per_ms
                                                          : std::numeric_limits<double>::infinity();
          gemm_anchors[i].flops_per_ms = std::max(std::min(std::max(gemm_anchors[i].flops_per_ms, lo), hi), kMinRate);
          // A new anchor is a new knot, a revision at any rate: the curve beside it is now interpolated from it (equal
          // to before only up to rounding).  An existing one revises only if it moved; held at a neighbour, it did not.
          if (inserted || gemm_anchors[i].flops_per_ms != before) {
            updated = true;
            stamp_observed(SpeedParam::gpu_compute);  // the curve's shape at a width, its peak unchanged
          }
        }
      }
    }
  }

  if (updated || fitted_moved) ++online_samples;
  if (updated) ++price_revision;
  if (allow_version_bump && (updated || fitted_moved)) commit_version_if_drifted();
  return updated || fitted_moved;
}

bool HardwareSpeeds::commit_version_if_drifted() {
  const bool significant = rate_drifted(pcie_h2d_bytes_per_ms, version_anchor_h2d) ||
                           rate_drifted(pcie_d2h_bytes_per_ms, version_anchor_d2h) ||
                           rate_drifted(stage_bytes_per_ms, version_anchor_stage) ||
                           rate_drifted(gpu_hbm_bytes_per_ms, version_anchor_hbm) ||
                           rate_drifted(gpu_compute_flops_per_ms, version_anchor_compute) ||
                           anchors_drifted(gemm_anchors, version_anchor_gemm) ||
                           rate_drifted(fitted_host_read_bytes_per_ms, host_read_bytes_per_ms) ||
                           rate_drifted(fitted_cpu_cold_bytes_per_ms, cpu_cold_bytes_per_ms);
  if (!significant) return false;
  // The fitted rates the decode layout key reads live are taken now, with the bump that re-keys every plan.
  bool repriced = false;
  if (fitted_host_read_bytes_per_ms > 0.0 && fitted_host_read_bytes_per_ms != host_read_bytes_per_ms) {
    host_read_bytes_per_ms = fitted_host_read_bytes_per_ms;
    repriced = true;
  }
  if (fitted_cpu_cold_bytes_per_ms > 0.0 && fitted_cpu_cold_bytes_per_ms != cpu_cold_bytes_per_ms) {
    cpu_cold_bytes_per_ms = fitted_cpu_cold_bytes_per_ms;
    repriced = true;
  }
  if (repriced) ++price_revision;
  version_anchor_h2d = pcie_h2d_bytes_per_ms;
  version_anchor_d2h = pcie_d2h_bytes_per_ms;
  version_anchor_stage = stage_bytes_per_ms;
  version_anchor_hbm = gpu_hbm_bytes_per_ms;
  version_anchor_compute = gpu_compute_flops_per_ms;
  version_anchor_gemm = gemm_anchors;
  ++version;
  // Plans are re-priced at the new rates: their predictions start over against measurement.
  decode_reconciler.reset();
  prefill_reconciler.reset();
  return true;
}

double HardwareSpeeds::pcie_transfer_ms(uint64_t bytes, bool host_to_device, bool pinned) const {
  if (bytes == 0) return 0.0;
  const double pcie = host_to_device ? pcie_h2d_bytes_per_ms : pcie_d2h_bytes_per_ms;
  if (!(pcie > 0.0)) return 0.0;
  double ms = double(bytes) / pcie;
  if (!pinned && host_to_device && stage_bytes_per_ms > 0.0) ms = std::max(ms, double(bytes) / stage_bytes_per_ms);
  return ms;
}

bool SpeedFeedbackQueue::push(const ExecutionMetrics& m) {
  std::lock_guard<std::mutex> lock(mu_);
  if (q_.size() >= capacity_) {
    dropped_.fetch_add(1, std::memory_order_relaxed);
    q_.pop_front();
  }
  q_.push_back(m);
  return true;
}

size_t SpeedFeedbackQueue::drain_into(HardwareSpeeds* speeds, size_t max_items, bool allow_version_bump) {
  std::deque<ExecutionMetrics> local;
  {
    std::lock_guard<std::mutex> lock(mu_);
    if (max_items >= q_.size()) {
      local.swap(q_);
    } else {
      const auto cut = q_.begin() + std::ptrdiff_t(max_items);
      local.assign(std::make_move_iterator(q_.begin()), std::make_move_iterator(cut));
      q_.erase(q_.begin(), cut);
    }
  }
  size_t applied = 0;
  if (speeds) {
    for (const auto& m : local) {
      if (speeds->ingest(m, allow_version_bump)) ++applied;
    }
    // A bump an earlier held drain deferred is committed at the first drain allowed to.
    if (allow_version_bump) speeds->commit_version_if_drifted();
  }
  return applied;
}

size_t SpeedFeedbackQueue::pending() const {
  std::lock_guard<std::mutex> lock(mu_);
  return q_.size();
}

StepWorkEstimate estimate_manifest_step_work(const interfaces::ResourceManifest& manifest, int step_index,
                                             int64_t ctx_pos) {
  StepWorkEstimate out;
  if (step_index < 0 || size_t(step_index) >= manifest.steps.size()) return out;
  const auto& st = manifest.steps[size_t(step_index)];
  const int rows = std::max(st.rows, 1);

  // Derived strictly from the manifest's declared ResourceObjects (works for EVERY model family).  Every
  // weight and K/V byte below comes from one use, so the per-use split is exact (use_read_bytes).
  uint64_t dense_bytes = 0;
  uint64_t expert_bytes = 0;
  uint64_t expert_in_place_bytes = 0;
  uint64_t kv_bytes = 0;
  uint64_t row_bytes = 0;
  const bool experts_in_place = rows <= FLYX_MAX_ROWS;  // which expert bytes weight_read_bytes counts, below
  out.use_read_bytes.assign(st.uses.size(), 0.0);
  for (size_t i = 0; i < st.uses.size(); ++i) {
    const auto& u = st.uses[i];
    if (u.object < 0 || size_t(u.object) >= manifest.objects.size()) continue;
    const auto& obj = manifest.objects[size_t(u.object)];
    const uint64_t in_place_or_bytes = u.read_in_place_bytes > 0 ? u.read_in_place_bytes : u.bytes;
    switch (obj.kind) {
      case interfaces::ObjectKind::dense_weights:
      case interfaces::ObjectKind::embed_weights:
      case interfaces::ObjectKind::head_weights:
      case interfaces::ObjectKind::drafter_weights:
        dense_bytes += u.bytes;
        out.use_read_bytes[i] = double(u.bytes);
        break;
      case interfaces::ObjectKind::expert_group:
        expert_bytes += u.bytes;
        expert_in_place_bytes += in_place_or_bytes;
        out.use_read_bytes[i] = double(experts_in_place ? in_place_or_bytes : u.bytes);
        break;
      case interfaces::ObjectKind::kv_exact:
        kv_bytes += in_place_or_bytes;
        out.use_read_bytes[i] = double(in_place_or_bytes);
        break;
      case interfaces::ObjectKind::kv_draft:
        kv_bytes += u.bytes;
        out.use_read_bytes[i] = double(u.bytes);
        break;
      case interfaces::ObjectKind::row_result:
      case interfaces::ObjectKind::feature_tap:
        row_bytes += u.bytes;
        break;
      default:
        break;
    }
  }

  // Convert weight bytes to approximate parameter count (assuming ~0.6–1.0 B/param quantized average)
  // so roofline compute scales accurately with rows x weight size.
  const double active_weight_bytes =
      double(dense_bytes) + (experts_in_place ? double(expert_in_place_bytes) : double(expert_bytes));
  out.weight_read_bytes = active_weight_bytes;
  out.kv_read_bytes = double(kv_bytes);
  out.act_bytes = double(row_bytes);

  if (st.kind == interfaces::StepKind::embed) {
    out.compute_flops = double(rows) * 4096.0;  // table gather is bandwidth-bound
    out.launch_count = 1;
  } else if (st.kind == interfaces::StepKind::head) {
    // Head runs on 1 row in prefill, `rows` in decode; ~2 FLOPs per weight element.
    const double head_rows = step_prices_as_prefill(st, rows) ? 1.0 : double(rows);
    out.compute_flops = 2.0 * head_rows * (double(dense_bytes) * 1.25);
    out.launch_count = 2;
  } else {
    // Synthetic-manifest fallback (real models inject ExactStepWorkModel via PlanRequest::estimate_step_work):
    // scale KV attention FLOPs with effective context length when ctx_pos is provided.
    const double dense_params = double(dense_bytes) * 1.25;
    const double moe_eff_params = double(expert_bytes) * 1.6 * (rows > FLYX_MAX_ROWS ? 0.08 : 0.0625);
    const double gemm_flops = 2.0 * double(rows) * (dense_params + moe_eff_params);
    const double eff_ctx =
        step_prices_as_prefill(st, rows) ? (double(std::max<int64_t>(ctx_pos, 0)) + 0.5 * double(rows))
                                         : double(std::max<int64_t>(ctx_pos, 1));
    const double kv_scale = (kv_bytes > 0) ? double(kv_bytes) : (eff_ctx * 512.0);
    const double attn_flops = (kv_bytes > 0 || ctx_pos > 0) ? (2.0 * double(rows) * kv_scale * 0.5) : 0.0;
    out.compute_flops = gemm_flops + attn_flops;
    out.attn_flops = attn_flops;
    out.launch_count = (expert_bytes > 0) ? 8 : 5;
  }
  return out;
}

namespace {

bool is_weight_read_kind(interfaces::ObjectKind k) {
  using interfaces::ObjectKind;
  return k == ObjectKind::dense_weights || k == ObjectKind::expert_group || k == ObjectKind::embed_weights ||
         k == ObjectKind::head_weights || k == ObjectKind::drafter_weights;
}

bool is_kv_read_kind(interfaces::ObjectKind k) {
  return k == interfaces::ObjectKind::kv_exact || k == interfaces::ObjectKind::kv_draft;
}

// Appends step s's in-place credits (PrefillStepSpeeds::hbm_credits) and closes its range.  The link bytes follow the
// walk's Keep::host_read rule (resource_walk.cpp): a step's uses of one piece (object, slice) are one read of the sum
// of their read_in_place_bytes, else of the hull of their non-empty read ranges.  A piece's credit is what the estimate
// counted for those uses (use_read_bytes), at most its link bytes: the bytes both prices would read, once each.
bool append_step_hbm_credits(const interfaces::ResourceManifest& m, const interfaces::ResourceStep& st,
                             const StepWorkEstimate& w, size_t s, std::vector<size_t>* order, PrefillStepSpeeds* out,
                             std::string* err) {
  auto refuse = [&](const std::string& why) {
    if (err) *err = "build_step_speeds_from_hardware: step " + std::to_string(s) + " (" + st.name + "): " + why;
    return false;
  };
  auto kind_of = [&](const interfaces::StepUse& u, interfaces::ObjectKind* k) {
    if (u.object < 0 || size_t(u.object) >= m.objects.size()) return false;
    *k = m.objects[size_t(u.object)].kind;
    return true;
  };
  auto close = [&] {
    out->hbm_credit_begin.push_back(uint32_t(out->hbm_credits.size()));
    return true;
  };
  if (w.use_read_bytes.empty()) {
    for (const auto& u : st.uses) {
      interfaces::ObjectKind k;
      if (kind_of(u, &k) && (is_weight_read_kind(k) || is_kv_read_kind(k))) {
        ++out->hbm_unattributed_steps;
        break;
      }
    }
    return close();
  }
  if (w.use_read_bytes.size() != st.uses.size()) {
    return refuse("use_read_bytes has " + std::to_string(w.use_read_bytes.size()) + " entries for " +
                  std::to_string(st.uses.size()) + " uses");
  }
  double weight_sum = 0.0;
  double kv_sum = 0.0;
  for (size_t i = 0; i < st.uses.size(); ++i) {
    const double b = w.use_read_bytes[i];
    if (!std::isfinite(b) || b < 0.0) return refuse("a use_read_bytes entry is negative or not finite");
    if (b == 0.0) continue;
    interfaces::ObjectKind k;
    if (kind_of(st.uses[i], &k) && is_weight_read_kind(k)) {
      weight_sum += b;
    } else if (kind_of(st.uses[i], &k) && is_kv_read_kind(k)) {
      kv_sum += b;
    } else {
      return refuse("use_read_bytes credits a use that reads neither weights nor K/V");
    }
  }
  auto within = [](double part, double total) {
    const double t = std::max(0.0, total);
    return part <= t + 1e-9 * std::max(1.0, t);
  };
  if (!within(weight_sum, w.weight_read_bytes)) return refuse("use_read_bytes states more than weight_read_bytes");
  if (!within(kv_sum, w.kv_read_bytes)) return refuse("use_read_bytes states more than kv_read_bytes");

  order->clear();
  for (size_t i = 0; i < st.uses.size(); ++i) {
    interfaces::ObjectKind k;
    if (kind_of(st.uses[i], &k)) order->push_back(i);
  }
  std::sort(order->begin(), order->end(), [&](size_t a, size_t b) {
    const auto& x = st.uses[a];
    const auto& y = st.uses[b];
    if (x.object != y.object) return x.object < y.object;
    if (x.slice != y.slice) return x.slice < y.slice;
    return a < b;
  });
  for (size_t j = 0; j < order->size();) {
    const int object = st.uses[(*order)[j]].object;
    PrefillStepSpeeds::HbmCredit c;
    c.object = object;
    c.kv = is_kv_read_kind(m.objects[size_t(object)].kind);
    while (j < order->size() && st.uses[(*order)[j]].object == object) {
      const int slice = st.uses[(*order)[j]].slice;
      uint64_t in_place = 0, lo = 0, hi = 0;
      bool ranged = false;
      double counted = 0.0;
      for (; j < order->size() && st.uses[(*order)[j]].object == object && st.uses[(*order)[j]].slice == slice; ++j) {
        const size_t i = (*order)[j];
        const auto& u = st.uses[i];
        in_place += u.read_in_place_bytes;
        if (u.bytes > 0) {
          lo = ranged ? std::min(lo, u.offset) : u.offset;
          hi = ranged ? std::max(hi, u.offset + u.bytes) : u.offset + u.bytes;
          ranged = true;
        }
        counted += w.use_read_bytes[i];
      }
      const uint64_t link = in_place ? in_place : hi - lo;
      c.mapped_bytes += link;
      c.credit_bytes += std::min(counted, double(link));
    }
    if (c.mapped_bytes > 0) out->hbm_credits.push_back(c);
  }
  return close();
}

}  // namespace

bool build_step_speeds_from_hardware(const interfaces::ResourceManifest& manifest, const HardwareSpeeds& speeds,
                                     const StepWorkEstimateFn& work_fn, PrefillStepSpeeds* out, std::string* err) {
  if (!out) {
    if (err) *err = "build_step_speeds_from_hardware: null output";
    return false;
  }
  *out = {};
  if (!speeds.valid()) {
    if (err) *err = "build_step_speeds_from_hardware: HardwareSpeeds has unmeasured rates";
    return false;
  }
  if (manifest.steps.empty()) {
    if (err) *err = "build_step_speeds_from_hardware: manifest has no steps";
    return false;
  }

  out->pcie_h2d_bytes_per_ms = speeds.pcie_h2d_bytes_per_ms;
  out->pcie_d2h_bytes_per_ms =
      (speeds.pcie_d2h_bytes_per_ms > 0.0) ? speeds.pcie_d2h_bytes_per_ms : speeds.pcie_h2d_bytes_per_ms;
  out->stage_bytes_per_ms =
      (speeds.stage_bytes_per_ms > 0.0) ? speeds.stage_bytes_per_ms : speeds.pcie_h2d_bytes_per_ms;
  out->decode_pageable_copy_bytes_per_ms =
      (speeds.decode_copy_bytes_per_ms > 0.0) ? speeds.decode_copy_bytes_per_ms : out->stage_bytes_per_ms;
  out->host_ddr_bytes_per_ms = speeds.effective_host_ddr_bytes_per_ms();
  out->pcie_mapped_bytes_per_ms = speeds.mapped_read_bytes_per_ms();  // price_host_read_ms's rate (H2D when unmeasured)
  out->host_pin_alloc_bytes_per_ms = speeds.host_pin_alloc_bytes_per_ms;
  out->vmm = speeds.vmm;
  out->step_compute_ms.resize(manifest.steps.size(), 0.0);

  // A manifest that states no position: chunk starts from the visit-0 rows (relative to the request, one per chunk).
  std::vector<int> chunk_rows;
  for (const auto& st : manifest.steps) {
    if (st.chunk >= 0 && size_t(st.chunk) >= chunk_rows.size()) chunk_rows.resize(size_t(st.chunk) + 1, 0);
  }
  std::vector<int> seen_slice_max(chunk_rows.size(), -1);
  for (const auto& st : manifest.steps) {
    if (st.kind == interfaces::StepKind::layer && st.visit == 0 && st.chunk >= 0 &&
        st.slice > seen_slice_max[size_t(st.chunk)]) {
      seen_slice_max[size_t(st.chunk)] = st.slice;
      chunk_rows[size_t(st.chunk)] += std::max(st.rows, 0);
    }
  }
  std::vector<int64_t> chunk_base(chunk_rows.size(), 0);
  for (size_t c = 1; c < chunk_rows.size(); ++c) chunk_base[c] = chunk_base[c - 1] + chunk_rows[c - 1];

  out->step_parts.reserve(manifest.steps.size());
  out->hbm_credit_begin.reserve(manifest.steps.size() + 1);
  out->hbm_credit_begin.push_back(0);
  std::vector<size_t> order;  // a step's uses by piece (object, slice), then position
  for (size_t s = 0; s < manifest.steps.size(); ++s) {
    const auto& st = manifest.steps[s];
    const int r = std::max(st.rows, 1);
    const int64_t ctx_pos = step_pricing_position(
        st, (st.chunk >= 0 && size_t(st.chunk) < chunk_base.size()) ? chunk_base[size_t(st.chunk)] : 0);
    const StepWorkEstimate w = work_fn ? work_fn(int(s), r, ctx_pos)
                                       : estimate_manifest_step_work(manifest, int(s), ctx_pos);
    out->step_parts.push_back(speeds.step_compute_parts(w, r));
    out->step_compute_ms[s] = out->step_parts.back().priced_ms;  // == price_step_compute_ms(w, r)
    if (!append_step_hbm_credits(manifest, st, w, s, &order, out, err)) return false;
  }
  return true;
}

}  // namespace flyx::plan
