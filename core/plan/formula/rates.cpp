// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/plan/formula/rates.h"

#include "flyx/cold_split.h"
#include <cmath>
#include <numeric>
namespace flyx::plan {
using namespace interfaces;
namespace {
double time_for(double n, double rate) {
  return rate > 0 ? n / rate : 0.;
}
double positive(double x, double fallback) {
  return x > 0 ? x : fallback;
}
bool ok(double x) {
  return x > 0 && std::isfinite(x);
}
}  // namespace
HardwareProbe HardwareProbe::conservative_defaults() {
  HardwareProbe s;
  s.pcie_h2d_bytes_per_ms = s.pcie_d2h_bytes_per_ms = 12e6;
  s.stage_bytes_per_ms = 8e6;
  s.decode_copy_bytes_per_ms = 15e6;
  s.host_read_bytes_per_ms = 8e6;
  s.gpu_hbm_bytes_per_ms = 200e6;
  s.gpu_compute_flops_per_ms = 10e9;
  s.gpu_attn_flops_per_ms = 5e9;
  return s;
}
bool HardwareProbe::cold_cpu_executable(int l) const {
  return size_t(l) < cold_layer_caps.size() &&
         (cold_layer_caps[l] & (FLYX_COLD_CAP_CPU_WHOLE | FLYX_COLD_CAP_CPU_GATE_UP));
}
bool HardwareProbe::cold_cpu_auto_eligible(int l) const {
  return cpu_cold_bit_exact_with_gpu && cold_cpu_executable(l) && (cold_layer_caps[l] & FLYX_COLD_CAP_CPU_WHOLE) &&
         (cold_layer_caps[l] & FLYX_COLD_CAP_CPU_EXACT);
}
double HardwareProbe::mapped_read_bytes_per_ms() const {
  return positive(pcie_mapped_bytes_per_ms, positive(host_read_bytes_per_ms, pcie_h2d_bytes_per_ms));
}
double HardwareProbe::effective_host_ddr_bytes_per_ms() const {
  double rate = 0;
  auto observe = [&](double v) {
    if (ok(v)) rate = std::max(rate, v);
  };
  observe(pcie_h2d_bytes_per_ms);
  observe(pcie_d2h_bytes_per_ms);
  observe(2 * stage_bytes_per_ms);
  observe(2 * decode_copy_bytes_per_ms);
  for (auto& point : ddr_contention_curve)
    if (ok(point.cpu_read_bytes_per_ms) && ok(point.gpu_read_bytes_per_ms))
      observe(point.cpu_read_bytes_per_ms + point.gpu_read_bytes_per_ms);
  return rate;
}
double HardwareProbe::query_metric(MetricId id) const {
  const double values[] = {pcie_h2d_bytes_per_ms,
                           pcie_d2h_bytes_per_ms,
                           stage_bytes_per_ms,
                           decode_copy_bytes_per_ms,
                           gpu_hbm_bytes_per_ms,
                           gpu_compute_flops_per_ms,
                           gpu_attn_flops_per_ms,
                           gpu_launch_overhead_ms,
                           pcie_mapped_bytes_per_ms,
                           gather_overhead_ms,
                           gather_save_per_cold_ms,
                           cpu_cold_bytes_per_ms,
                           cpu_cold_flops_per_ms,
                           effective_host_ddr_bytes_per_ms(),
                           vmm ? vmm->access_ms_per_granule + vmm->map_ms_per_granule + vmm->unmap_ms_per_granule : 0,
                           kv_index_scan_overhead_ms,
                           host_pin_alloc_bytes_per_ms};
  return size_t(id) < std::size(values) ? values[size_t(id)] : 0;
}
double HardwareProbe::effective_flops_per_ms(int rows) const {
  const ComputeAnchor* last = nullptr;
  for (auto& a : gemm_anchors)
    if (a.flops_per_ms > 0) {
      if (a.rows >= rows) {
        if (!last || a.rows == last->rows) return a.flops_per_ms;
        return std::lerp(last->flops_per_ms, a.flops_per_ms, double(rows - last->rows) / (a.rows - last->rows));
      }
      last = &a;
    }
  return last ? last->flops_per_ms : gpu_compute_flops_per_ms;
}
double StepCosts::StepParts::price_ms(double weights, double kv) const {
  auto attention = std::max(attn_compute_ms, time_for(std::max(0., kv_bytes - kv), hbm_bytes_per_ms));
  auto dense = std::max(gemm_compute_ms, time_for(std::max(0., weight_bytes - weights) + act_bytes, hbm_bytes_per_ms));
  return std::max(1e-4, attention + (has_cpu_cold ? std::max(cpu_cold_ms, dense) : dense) + floor_ms);
}
StepCosts::StepParts HardwareProbe::step_compute_parts(const StepWorkEstimate& w, int rows) const {
  StepCosts::StepParts p;
  constexpr double epsilon = 1e-6;
  p.hbm_bytes_per_ms = std::max(epsilon, gpu_hbm_bytes_per_ms);
  p.weight_bytes = std::max(0., w.weight_read_bytes);
  p.act_bytes = std::max(0., w.act_bytes);
  p.kv_bytes = std::max(0., w.kv_read_bytes);
  const double rate = std::max(epsilon, effective_flops_per_ms(rows));
  p.gemm_compute_ms = std::max(0., w.compute_flops - w.attn_flops) / rate;
  p.attn_compute_ms = std::max(0., w.attn_flops) / std::max(epsilon, positive(gpu_attn_flops_per_ms, rate));
  p.floor_ms = std::max(0., gpu_launch_overhead_ms) * std::max(1, w.launch_count);
  if (w.cold_weight_bytes > 0) {
    p.has_cpu_cold = true;
    p.cpu_cold_ms =
        price_host_compute_ms(uint64_t(std::ceil(w.cold_weight_bytes)),
                              uint64_t(std::ceil(std::max(0., w.row_handoff_bytes))), std::max(0., w.cold_flops));
  }
  p.priced_ms = p.price_ms(0, 0);
  return p;
}
double HardwareProbe::price_step_compute_ms(const StepWorkEstimate& w, int rows) const {
  return step_compute_parts(w, rows).priced_ms;
}
double HardwareProbe::price_host_read_ms(uint64_t n) const {
  return time_for(double(n), mapped_read_bytes_per_ms());
}
double HardwareProbe::price_host_compute_ms(uint64_t n, uint64_t hand, double flops) const {
  if (cpu_cold_bytes_per_ms <= 0) return INFINITY;
  return cpu_wake_ms + std::max(time_for(double(n), cpu_cold_bytes_per_ms), time_for(flops, cpu_cold_flops_per_ms)) +
         pcie_transfer_ms(hand, true, true) + pcie_transfer_ms(hand, false, true);
}
ColdMoeCost HardwareProbe::price_cold_moe_ms(int rows, double hot, double bytes, double flops, double count,
                                             uint64_t hand, bool cpu, bool force) const {
  ColdMoeCost c;
  double gpu = time_for(flops, effective_flops_per_ms(rows)), read = time_for(bytes, mapped_read_bytes_per_ms());
  c.gpu_mapped_ms = hot + std::max(gpu, read);
  c.gpu_gather_ms = std::max(hot, time_for(bytes, pcie_h2d_bytes_per_ms)) + gpu + gather_overhead_ms;
  if (gather_save_per_cold_ms > 0)
    c.gpu_gather_ms = std::max(hot + gpu, c.gpu_mapped_ms + gather_overhead_ms - count * gather_save_per_cold_ms);
  c.cpu_overlap_ms = c.hybrid_split_ms = INFINITY;
  if ((cpu || force) && cpu_cold_bytes_per_ms > 0) {
    c.cpu_overlap_ms = std::max(hot, price_host_compute_ms(uint64_t(bytes), hand, flops));
    for (auto& pt : ddr_contention_curve) {
      if (pt.cpu_read_bytes_per_ms <= 0 || pt.gpu_read_bytes_per_ms <= 0 || count <= 1) continue;
      auto portion = std::clamp(
          (hot * pt.gpu_read_bytes_per_ms + bytes) / (1 + pt.gpu_read_bytes_per_ms / pt.cpu_read_bytes_per_ms), 0.,
          bytes);
      auto split = std::max(hot + (bytes - portion) / pt.gpu_read_bytes_per_ms, portion / pt.cpu_read_bytes_per_ms);
      c.hybrid_split_ms = std::min(c.hybrid_split_ms, split + pcie_transfer_ms(hand, true, true));
    }
  }
  std::array<double, 4> choices = {c.gpu_mapped_ms, c.gpu_gather_ms, c.cpu_overlap_ms, c.hybrid_split_ms};
  auto i =
      force && std::isfinite(c.cpu_overlap_ms) ? 2 : std::min_element(choices.begin(), choices.end()) - choices.begin();
  c.best = ColdStrategy(i);
  c.best_ms = choices[i];
  return c;
}
flyx_cold_split HardwareProbe::cold_split_costs(double b, double flops, int hidden) const {
  auto ns = [](double ms) { return uint32_t(std::clamp(std::round(ms * 1e6), 0., double(UINT32_MAX))); };
  flyx_cold_split p{};
  p.gpu_read_ns = ns(time_for(b, mapped_read_bytes_per_ms()));
  p.cpu_read_ns = ns(time_for(b, cpu_cold_bytes_per_ms));

  for (auto& pt : ddr_contention_curve)
    if (pt.cpu_threads == cold_worker_threads) {
      p.shared_gpu_ns = ns(time_for(b, pt.gpu_read_bytes_per_ms));
      p.shared_cpu_ns = ns(time_for(b, pt.cpu_read_bytes_per_ms));
    }
  p.gpu_route_ns = ns(time_for(flops, effective_flops_per_ms(1)));
  p.cpu_route_ns = ns(time_for(flops, cpu_cold_flops_per_ms));
  p.resident_ns = ns(time_for(b, gpu_hbm_bytes_per_ms));
  p.wake_ns = ns(gpu_launch_overhead_ms);
  p.row_transfer_ns = ns(pcie_transfer_ms(hidden * 4, true, true) + pcie_transfer_ms(hidden * 4, false, true));
  return p;
}
double HardwareProbe::expected_split_ms(const flyx_cold_split& p, int rows, int top, double mean, double routes,
                                        double hot) {
  int count = int(std::ceil(mean)), pairs = int(std::round(routes));
  double best = INFINITY;
  for (int take = 0; take <= count; take++) {
    int used = count ? int(std::round(double(take) * pairs / count)) : 0;
    double t = cold_split::cost(p, rows, 0, std::max(0, rows * top - pairs), count, pairs, take, used) * 1e-6;
    best = std::min(best, std::max(hot, t));
  }
  return best;
}
double HardwareProbe::pcie_transfer_ms(uint64_t n, bool to, bool pinned) const {
  return time_for(double(n), to ? pcie_h2d_bytes_per_ms : positive(pcie_d2h_bytes_per_ms, pcie_h2d_bytes_per_ms)) +
         (pinned ? 0 : time_for(double(n), positive(decode_copy_bytes_per_ms, stage_bytes_per_ms)));
}
TransitionTiming HardwareProbe::price_transition_components(const TransitionBytes& b) const {
  TransitionTiming t;
  t.decode_copy_back_ms =
      pcie_transfer_ms(b.h2d_pinned_bytes, true, true) + pcie_transfer_ms(b.h2d_pageable_bytes, true, false);
  t.kv_reload_ms = pcie_transfer_ms(b.kv_reload_bytes, true, true);
  t.d2h_ms = pcie_transfer_ms(b.d2h_bytes, false, true) + pcie_transfer_ms(b.d2h_pageable_bytes, false, false);
  t.stage_ring_alloc_ms = time_for(double(b.stage_ring_alloc_bytes), host_pin_alloc_bytes_per_ms);
  t.vmm_ms = query_metric(MetricId::kVmmGranuleCost) * b.vmm_granules;
  t.total_ms = t.decode_copy_back_ms + t.kv_reload_ms + t.d2h_ms + t.stage_ring_alloc_ms + t.vmm_ms;
  return t;
}
double HardwareProbe::price_transition_ms(const TransitionBytes& b) const {
  return price_transition_components(b).total_ms;
}
double HardwareProbe::param_value(SpeedParam id) const {
  const double vals[] = {gpu_hbm_bytes_per_ms, pcie_h2d_bytes_per_ms, pcie_d2h_bytes_per_ms,   host_read_bytes_per_ms,
                         stage_bytes_per_ms,   cpu_cold_bytes_per_ms, gpu_compute_flops_per_ms};
  return size_t(id) < std::size(vals) ? vals[size_t(id)] : 0;
}
double HardwareProbe::param_estimate(SpeedParam id) const {
  if (id == SpeedParam::host_read && fitted_host_read_bytes_per_ms > 0) return fitted_host_read_bytes_per_ms;
  if (id == SpeedParam::cpu_cold && fitted_cpu_cold_bytes_per_ms > 0) return fitted_cpu_cold_bytes_per_ms;
  return param_value(id);
}
double HardwareProbe::param_anchor(SpeedParam id) const {
  return positive(param_stamps[size_t(id)].anchor, param_value(id));
}
void HardwareProbe::stamp_probe(SpeedParam id) {
  param_stamps[size_t(id)] = {ParamProvenance::kProbe, 0, param_value(id)};
  ++param_version;
}
void HardwareProbe::stamp_prior(SpeedParam id) {
  param_stamps[size_t(id)] = {ParamProvenance::kPrior, 0, param_value(id)};
  ++param_version;
}
void HardwareProbe::stamp_observed(SpeedParam id) {
  auto& s = param_stamps[size_t(id)];
  s.source = ParamProvenance::kObserved;
  ++s.samples;
  ++param_version;
}
ParamSnapshot HardwareProbe::snapshot() const {
  ParamSnapshot s;
  s.version = param_version;
  for (size_t i = 0; i < s.params.size(); i++)
    s.params[i] = {param_estimate(SpeedParam(i)), param_stamps[i].source, param_stamps[i].samples};
  return s;
}
bool PredictionReconciler::observe(double model, double real) {
  if (!ok(model) || !ok(real)) return false;
  auto error = std::clamp(std::log(real / model), -std::log(4.), std::log(4.));
  ewma_log_ratio_ = std::lerp(ewma_log_ratio_, error, since_reset_ ? kAlpha : 1.);
  ++since_reset_;
  ++reconciled_;
  return true;
}
double PredictionReconciler::ewma_rel_error() const {
  return std::expm1(ewma_log_ratio_);
}
bool PredictionReconciler::drift_detected() const {
  return since_reset_ >= kMinSamples && std::abs(ewma_rel_error()) >= kDriftRelError;
}
using Rates = std::array<double, 3>;
DecodeRoundRegression::Fit DecodeRoundRegression::observe(const Rates& bytes, double ms, const Rates& prior) {
  if (!ok(ms) || std::any_of(bytes.begin(), bytes.end(), [](double n) { return !std::isfinite(n) || n < 0; }))
    return fit(prior);
  if (n_eff_ > kMinSamples) {
    auto current = fit(prior);
    double prediction = current.intercept_ms;
    for (int i = 0; i < 3; ++i) prediction += time_for(bytes[i], current.rate_bytes_per_ms[i]);
    if (prediction > 0) ms = std::clamp(ms, prediction * (1 - kHuberRel), prediction * (1 + kHuberRel));
  }
  constexpr double decay = 1. - 1. / kWindow;
  double x[] = {bytes[0], bytes[1], bytes[2], 1.};
  for (int i = 0; i < 4; ++i) {
    for (int j = 0; j < 4; ++j) sxx_[i][j] = decay * sxx_[i][j] + x[i] * x[j];
    sxy_[i] = decay * sxy_[i] + x[i] * ms;
  }
  n_eff_ = decay * n_eff_ + 1.;
  return fit(prior);
}
DecodeRoundRegression::Fit DecodeRoundRegression::fit(const Rates& prior) const {
  Fit out;
  out.rate_bytes_per_ms = prior;
  out.n_eff = n_eff_;
  if (n_eff_ < kMinSamples) return out;
  // Centre the three independent traffic counters to leave launch latency out of the slopes.
  double a[3][7]{}, scale[3]{};
  for (int i = 0; i < 3; ++i) scale[i] = std::max(1., sxx_[i][3] / n_eff_);
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) a[i][j] = (sxx_[i][j] - sxx_[i][3] * sxx_[j][3] / n_eff_) / scale[i] / scale[j];
    a[i][i] += kRidgeWeight;
    a[i][3 + i] = 1;
    a[i][6] = (sxy_[i] - sxx_[i][3] * sxy_[3] / n_eff_) / scale[i] + kRidgeWeight * time_for(scale[i], prior[i]);
  }
  for (int i = 0; i < 3; ++i) {
    auto d = a[i][i];
    if (d <= 0) return out;
    for (double& v : a[i]) v /= d;
    for (int j = 0; j < 3; ++j)
      if (j != i) {
        auto f = a[j][i];
        for (int k = 0; k < 7; ++k) a[j][k] -= f * a[i][k];
      }
  }
  out.intercept_ms = sxy_[3] / n_eff_;
  for (int i = 0; i < 3; ++i) {
    out.partial_cv[i] = std::sqrt(std::max(0., 1. / a[i][i + 3] - kRidgeWeight) / n_eff_);
    if (out.partial_cv[i] >= kMinPartialCv && a[i][6] > 0) {
      out.identified[i] = true;
      out.rate_bytes_per_ms[i] = scale[i] / a[i][6];
    }
    out.intercept_ms -= time_for(sxx_[i][3] / n_eff_, out.rate_bytes_per_ms[i]);
  }
  return out;
}
bool HardwareProbe::ingest(const ExecutionMetrics& m, bool bump) {
  auto& reconciler = m.is_decode_round ? decode_reconciler : prefill_reconciler;
  reconciler.observe(m.predicted_ms, m.actual_ms);
  bool changed = false;
  // Preserve the base of a batch even when a launch defers invalidation.
  if (!version_anchor_h2d) version_anchor_h2d = pcie_h2d_bytes_per_ms;
  if (!version_anchor_d2h) version_anchor_d2h = pcie_d2h_bytes_per_ms;
  if (!version_anchor_stage) version_anchor_stage = stage_bytes_per_ms;
  if (!version_anchor_compute) version_anchor_compute = gpu_compute_flops_per_ms;
  if (!version_anchor_hbm) version_anchor_hbm = gpu_hbm_bytes_per_ms;
  auto learn = [&](SpeedParam p, double& rate, double sample) {
    if (!ok(sample)) return;
    auto& stamp = param_stamps[size_t(p)];
    if (!stamp.anchor) stamp.anchor = positive(param_value(p), sample);
    double clipped = std::clamp(sample, kObservedFloor * stamp.anchor, kObservedCeil * stamp.anchor);
    double alpha = (p == SpeedParam::gpu_compute && !online_wide_samples) ? .55 : .15;
    rate = std::lerp(positive(rate, param_value(p)), clipped, alpha);
    stamp_observed(p);
    changed = true;
  };
  learn(SpeedParam::pcie_h2d, pcie_h2d_bytes_per_ms, time_for(double(m.h2d_bytes), m.h2d_ms));
  learn(SpeedParam::pcie_d2h, pcie_d2h_bytes_per_ms, time_for(double(m.d2h_bytes), m.d2h_ms));
  if (m.stage_exclusive) learn(SpeedParam::stage, stage_bytes_per_ms, time_for(double(m.stage_bytes), m.stage_ms));
  if (m.is_decode_round && m.decode_features && ok(m.compute_ms)) {
    auto fit = decode_regression.observe(
        {m.hbm_bytes, m.host_read_bytes, m.cpu_cold_bytes}, m.compute_ms,
        {param_anchor(SpeedParam::hbm), param_anchor(SpeedParam::host_read), param_anchor(SpeedParam::cpu_cold)});
    if (m.hbm_bytes < 0 || m.host_read_bytes < 0 || m.cpu_cold_bytes < 0 ||
        !std::isfinite(m.hbm_bytes + m.host_read_bytes + m.cpu_cold_bytes))
      return false;
    ++decode_regression_samples;
    if (fit.identified[0]) learn(SpeedParam::hbm, gpu_hbm_bytes_per_ms, fit.rate_bytes_per_ms[0]);
    if (fit.identified[1]) learn(SpeedParam::host_read, fitted_host_read_bytes_per_ms, fit.rate_bytes_per_ms[1]);
    if (fit.identified[2]) learn(SpeedParam::cpu_cold, fitted_cpu_cold_bytes_per_ms, fit.rate_bytes_per_ms[2]);
  } else if (m.compute_events && !m.host_in_kernels && !m.cpu_in_kernels && m.compute_ms > 0) {
    if (m.is_decode_round)
      learn(SpeedParam::hbm, gpu_hbm_bytes_per_ms, m.total_weight_bytes / m.compute_ms);
    else if (m.total_flops > 0) {
      const double previous = gpu_compute_flops_per_ms;
      learn(SpeedParam::gpu_compute, gpu_compute_flops_per_ms, m.total_flops / m.compute_ms);
      if (previous > 0)
        for (auto& anchor : gemm_anchors) anchor.flops_per_ms *= gpu_compute_flops_per_ms / previous;
      ++online_wide_samples;
    }
  }
  if (changed) {
    ++online_samples;
    ++price_revision;
    if (bump) commit_version_if_drifted();
  }
  return changed;
}
bool HardwareProbe::commit_version_if_drifted() {
  auto drift = [](double x, double y) { return x > 0 && y > 0 && std::abs(x - y) > .1 * y; };
  bool change = drift_detected() || drift(fitted_host_read_bytes_per_ms, host_read_bytes_per_ms) ||
                drift(fitted_cpu_cold_bytes_per_ms, cpu_cold_bytes_per_ms);
  auto check = [&](double& old, double live) {
    if (old > 0 && std::abs(live - old) > .1 * old) change = true;
    if (!old) old = live;
  };
  check(version_anchor_h2d, pcie_h2d_bytes_per_ms);
  check(version_anchor_d2h, pcie_d2h_bytes_per_ms);
  check(version_anchor_stage, stage_bytes_per_ms);
  check(version_anchor_compute, gpu_compute_flops_per_ms);
  check(version_anchor_hbm, gpu_hbm_bytes_per_ms);
  if (change) {
    if (fitted_host_read_bytes_per_ms > 0) host_read_bytes_per_ms = fitted_host_read_bytes_per_ms;
    if (fitted_cpu_cold_bytes_per_ms > 0) cpu_cold_bytes_per_ms = fitted_cpu_cold_bytes_per_ms;
    ++version;
    version_anchor_h2d = pcie_h2d_bytes_per_ms;
    version_anchor_d2h = pcie_d2h_bytes_per_ms;
    version_anchor_stage = stage_bytes_per_ms;
    version_anchor_hbm = gpu_hbm_bytes_per_ms;
    version_anchor_compute = gpu_compute_flops_per_ms;
    version_anchor_gemm = gemm_anchors;
    decode_reconciler.reset();
    prefill_reconciler.reset();
  }
  return change;
}
bool SpeedFeedbackQueue::push(const ExecutionMetrics& m) {
  std::lock_guard lock(mu_);
  if (q_.size() >= capacity_) {
    ++dropped_;
    return false;
  }
  q_.push_back(m);
  return true;
}
size_t SpeedFeedbackQueue::pending() const {
  std::lock_guard lock(mu_);
  return q_.size();
}
size_t SpeedFeedbackQueue::drain_into(HardwareProbe* s, size_t max, bool bump) {
  if (!s) return 0;
  std::deque<ExecutionMetrics> batch;
  {
    std::lock_guard lock(mu_);
    while (!q_.empty() && batch.size() < max) {
      batch.push_back(q_.front());
      q_.pop_front();
    }
  }
  for (auto& m : batch) s->ingest(m, false);
  if (bump) s->commit_version_if_drifted();
  return batch.size();
}
bool SpeedFeedbackQueue::claim_decode_sample(uint64_t interval, bool eligible) {
  auto round = decode_rounds_.fetch_add(1);
  if (!eligible || !interval) return false;
  auto due = next_decode_sample_.load();
  while (round >= due)
    if (next_decode_sample_.compare_exchange_weak(due, round + interval)) return true;
  return false;
}
}  // namespace flyx::plan
