// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/plan/hardware_speeds.h"

#include <algorithm>
#include <cmath>
#include <limits>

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
  // Clamp wild outlier ratios (>4x or <0.25x) so a single OS scheduling hiccup cannot corrupt the speed table.
  const double clamped = std::clamp(obs, cur * 0.25, cur * 4.0);
  return cur * (1.0 - alpha) + clamped * alpha;
}

}  // namespace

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
    case MetricId::kStrataScanOvhMs: return strata_scan_overhead_ms;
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
  const double hbm_rate = std::max(gpu_hbm_bytes_per_ms, kMinRate);
  const double gemm_rate = std::max(effective_flops_per_ms(rows), kMinRate);
  const double attn_rate = (gpu_attn_flops_per_ms > 0.0) ? gpu_attn_flops_per_ms : gemm_rate;

  const double gemm_flops = std::max(0.0, work.compute_flops - work.attn_flops);
  const double gemm_compute_ms = gemm_flops / gemm_rate;
  const double attn_compute_ms = std::max(0.0, work.attn_flops) / std::max(attn_rate, kMinRate);
  const double kv_mem_ms = std::max(0.0, work.kv_read_bytes) / hbm_rate;
  const double ffn_mem_ms = (std::max(0.0, work.weight_read_bytes) + std::max(0.0, work.act_bytes)) / hbm_rate;

  // Attention (KV read + SDPA) runs sequentially before the MoE router; only GPU hot FFN/MoE overlaps CPU cold MoE.
  const double attn_ms = std::max(attn_compute_ms, kv_mem_ms);
  const double ffn_gpu_ms = std::max(gemm_compute_ms, ffn_mem_ms);
  const double floor_ms = std::max(0.0, gpu_launch_overhead_ms) * double(std::max(work.launch_count, 1));
  double ffn_ms = ffn_gpu_ms;

  if (work.cold_weight_bytes > 0.0) {
    const double cpu_ms =
        price_host_compute_ms(uint64_t(std::ceil(work.cold_weight_bytes)),
                              uint64_t(std::ceil(std::max(0.0, work.row_handoff_bytes))));
    // CPU cold experts overlap only with GPU hot FFN/MoE (never with Attention's preceding KV read).
    ffn_ms = std::max(ffn_gpu_ms, cpu_ms);
  }
  const double step_ms = attn_ms + ffn_ms + floor_ms;
  return std::max(step_ms, 1e-4);
}

double HardwareSpeeds::price_host_read_ms(uint64_t read_in_place_bytes) const {
  if (read_in_place_bytes == 0) return 0.0;
  const double rate = (host_read_bytes_per_ms > 0.0) ? host_read_bytes_per_ms : pcie_h2d_bytes_per_ms;
  if (!(rate > 0.0)) return 0.0;
  return double(read_in_place_bytes) / rate;
}

double HardwareSpeeds::price_host_compute_ms(uint64_t cold_weight_bytes, uint64_t row_handoff_bytes) const {
  if (cold_weight_bytes == 0) return 0.0;
  const double cpu_rate = (cpu_cold_bytes_per_ms > 0.0) ? cpu_cold_bytes_per_ms
                                                        : std::max(stage_bytes_per_ms * 0.6, kMinRate);
  const double xfer_rate = std::max(pcie_h2d_bytes_per_ms, kMinRate);
  const double compute_ms = double(cold_weight_bytes) / cpu_rate;
  const double handoff_ms = (row_handoff_bytes > 0) ? (double(row_handoff_bytes) / xfer_rate) : 0.0;
  return compute_ms + handoff_ms;
}

bool HardwareSpeeds::ingest(const ExecutionMetrics& m) {
  bool updated = false;
  if (m.h2d_bytes >= (1ull << 20) && m.h2d_ms > 0.05) {
    const double obs = safe_rate(double(m.h2d_bytes), m.h2d_ms);
    if (obs > 0.0) {
      pcie_h2d_bytes_per_ms = blend_rate(pcie_h2d_bytes_per_ms, obs, kOnlineEwmaAlpha);
      updated = true;
    }
  }
  if (m.d2h_bytes >= (1ull << 20) && m.d2h_ms > 0.05) {
    const double obs = safe_rate(double(m.d2h_bytes), m.d2h_ms);
    if (obs > 0.0) {
      pcie_d2h_bytes_per_ms = blend_rate(pcie_d2h_bytes_per_ms, obs, kOnlineEwmaAlpha);
      updated = true;
    }
  }
  if (m.stage_bytes >= (1ull << 20) && m.stage_ms > 0.05) {
    const double obs = safe_rate(double(m.stage_bytes), m.stage_ms);
    if (obs > 0.0) {
      stage_bytes_per_ms = blend_rate(stage_bytes_per_ms, obs, kOnlineEwmaAlpha);
      updated = true;
    }
  }
  if (m.compute_ms > 0.1 && m.rows > 0) {
    if (m.is_decode_round && m.total_weight_bytes > 0.0) {
      const double obs_bw = safe_rate(m.total_weight_bytes, m.compute_ms);
      if (obs_bw > 0.0) {
        gpu_hbm_bytes_per_ms = blend_rate(gpu_hbm_bytes_per_ms, obs_bw, kOnlineEwmaAlpha);
        updated = true;
      }
    } else if (!m.is_decode_round && m.total_flops > 0.0) {
      const double obs_flops = safe_rate(m.total_flops, m.compute_ms);
      if (obs_flops > 0.0) {
        if (m.rows >= 512) {
          // Converge briskly on the first real wide compute pass (replacing the heuristic seed), then apply gentle
          // EWMA refinement so transient load jitter never whipsaws the model's compute efficiency curve.
          // Normalize the observation by the curve's utilization at m.rows so wide-row peaks stay consistent.
          const double old_compute = gpu_compute_flops_per_ms;
          const double cur_util =
              (old_compute > kMinRate) ? std::clamp(effective_flops_per_ms(m.rows) / old_compute, 0.20, 1.0) : 1.0;
          const double implied_peak = obs_flops / cur_util;
          const double alpha = (online_wide_samples == 0) ? 0.55 : kOnlineEwmaAlpha;
          const double new_compute = std::max(blend_rate(old_compute, implied_peak, alpha), kMinRate);
          gpu_compute_flops_per_ms = new_compute;
          if (old_compute > kMinRate) {
            const double ratio = new_compute / old_compute;
            for (auto& a : gemm_anchors) {
              a.flops_per_ms = std::max(a.flops_per_ms * ratio, kMinRate);
            }
            if (gpu_attn_flops_per_ms > kMinRate) {
              gpu_attn_flops_per_ms = std::max(gpu_attn_flops_per_ms * ratio, kMinRate);
            }
          }
          ++online_wide_samples;
        } else {
          // Narrow prefill pass (< 512 rows): refine the matching low-row utilization anchor only.
          bool matched = false;
          for (auto& a : gemm_anchors) {
            if (a.rows == m.rows) {
              a.flops_per_ms = blend_rate(a.flops_per_ms, obs_flops, kOnlineEwmaAlpha);
              matched = true;
              break;
            }
          }
          if (!matched && gemm_anchors.size() < 16) {
            gemm_anchors.push_back({m.rows, obs_flops});
            std::sort(gemm_anchors.begin(), gemm_anchors.end(),
                      [](const ComputeAnchor& x, const ComputeAnchor& y) { return x.rows < y.rows; });
          }
        }
        updated = true;
      }
    }
  }
  if (updated) {
    ++online_samples;
    auto drifted = [](double cur, double& anchor) -> bool {
      if (!(cur > 0.0)) return false;
      if (!(anchor > 0.0)) {
        anchor = cur;
        return false;
      }
      const double rel = std::abs(cur - anchor) / anchor;
      return rel >= 0.15;
    };
    const bool significant = drifted(pcie_h2d_bytes_per_ms, version_anchor_h2d) ||
                             drifted(pcie_d2h_bytes_per_ms, version_anchor_d2h) ||
                             drifted(stage_bytes_per_ms, version_anchor_stage) ||
                             drifted(gpu_hbm_bytes_per_ms, version_anchor_hbm) ||
                             drifted(gpu_compute_flops_per_ms, version_anchor_compute);
    if (significant) {
      version_anchor_h2d = pcie_h2d_bytes_per_ms;
      version_anchor_d2h = pcie_d2h_bytes_per_ms;
      version_anchor_stage = stage_bytes_per_ms;
      version_anchor_hbm = gpu_hbm_bytes_per_ms;
      version_anchor_compute = gpu_compute_flops_per_ms;
      ++version;
    }
  }
  return updated;
}

interfaces::LeafComputeTime HardwareSpeeds::lookup_compute(const std::string& kernel,
                                                           const interfaces::LayerDims& dims, int rows,
                                                           int64_t context_pos, bool /*prefill*/) const {
  if (!valid() || rows <= 0) return {0.0, interfaces::TimeCountedBy::unknown};
  StepWorkEstimate w;
  const double r = double(rows);
  const double h = double(std::max(dims.hidden, 0));
  const double nh = double(std::max(dims.n_heads, 0));
  const double nkv = double(std::max(dims.n_kv, 0));
  const double hd = double(std::max(dims.head_dim, 0));
  const double inter = double(std::max(dims.inter, 0));
  const double ctx = double(std::max<int64_t>(context_pos, rows));

  if (kernel.find("attn") != std::string::npos) {
    const double qkv_proj_flops = 2.0 * r * h * (nh * hd + 2.0 * nkv * hd + nh * hd);
    const double effective_ctx = (dims.sliding_window > 0) ? std::min(ctx, double(dims.sliding_window)) : ctx;
    const double sdpa_flops = 4.0 * r * nh * hd * effective_ctx;
    w.compute_flops = qkv_proj_flops + sdpa_flops;
    w.attn_flops = sdpa_flops;
    w.weight_read_bytes = std::max(0.0, dims.attn_qkv_bytes) + std::max(0.0, dims.attn_o_bytes);
    w.kv_read_bytes = 2.0 * effective_ctx * nkv * hd * 2.0;
  } else if (kernel.find("moe") != std::string::npos) {
    const double tk = double(std::max(dims.top_k, 1));
    const double ne = double(std::max(dims.n_experts, 1));
    const double einter = double(dims.expert_inter > 0 ? dims.expert_inter : dims.inter);
    const double touched = ne * interfaces::op_sizing::expected_expert_touch_share(rows, int(tk), int(ne));
    w.compute_flops = 2.0 * r * tk * (3.0 * h * einter) + 2.0 * r * h * ne;
    w.weight_read_bytes = touched * std::max(0.0, dims.moe_expert_one_bytes);
  } else {
    w.compute_flops = 2.0 * r * (3.0 * h * inter);
    w.weight_read_bytes = std::max(0.0, dims.dense_ffn_bytes);
  }
  return {price_step_compute_ms(w, rows), interfaces::TimeCountedBy::measurement};
}

interfaces::LeafComputeTime HardwareSpeeds::lookup_pcie_transfer(uint64_t bytes, bool host_to_device,
                                                                 bool pinned) const {
  if (bytes == 0) return {0.0, interfaces::TimeCountedBy::measurement};
  const double pcie = host_to_device ? pcie_h2d_bytes_per_ms : pcie_d2h_bytes_per_ms;
  if (!(pcie > 0.0)) return {0.0, interfaces::TimeCountedBy::unknown};
  double ms = double(bytes) / pcie;
  if (!pinned && host_to_device && stage_bytes_per_ms > 0.0) {
    ms = std::max(ms, double(bytes) / stage_bytes_per_ms);
  }
  return {ms, interfaces::TimeCountedBy::measurement};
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

size_t SpeedFeedbackQueue::drain_into(HardwareSpeeds* speeds) {
  std::deque<ExecutionMetrics> local;
  {
    std::lock_guard<std::mutex> lock(mu_);
    local.swap(q_);
  }
  size_t applied = 0;
  if (speeds) {
    for (const auto& m : local) {
      if (speeds->ingest(m)) ++applied;
    }
  }
  return applied;
}

size_t SpeedFeedbackQueue::pending() const {
  std::lock_guard<std::mutex> lock(mu_);
  return q_.size();
}

StepWorkEstimate estimate_manifest_step_work(const interfaces::ResourceManifest& manifest, int step_index,
                                             int64_t ctx_pos, const interfaces::LayerWork* optional_layer_work) {
  StepWorkEstimate out;
  if (step_index < 0 || size_t(step_index) >= manifest.steps.size()) return out;
  const auto& st = manifest.steps[size_t(step_index)];
  const int rows = std::max(st.rows, 1);

  if (optional_layer_work && optional_layer_work->valid && !optional_layer_work->stages.empty()) {
    out.launch_count = int(optional_layer_work->stages.size());
    for (const auto& stage : optional_layer_work->stages) {
      if (stage.device == interfaces::WorkStage::Device::gpu) {
        out.compute_flops += std::max(0.0, stage.flops);
        out.weight_read_bytes += std::max(0.0, stage.bytes);
        if (stage.stage_id.find("attn") != std::string::npos) {
          out.attn_flops += std::max(0.0, stage.flops);
        }
      } else if (stage.device == interfaces::WorkStage::Device::cpu) {
        out.cold_weight_bytes += std::max(0.0, stage.bytes);
      }
    }
    return out;
  }

  // Fallback derived strictly from the manifest's declared ResourceObjects (works for EVERY model family).
  uint64_t dense_bytes = 0;
  uint64_t expert_bytes = 0;
  uint64_t expert_in_place_bytes = 0;
  uint64_t kv_bytes = 0;
  uint64_t row_bytes = 0;
  for (const auto& u : st.uses) {
    if (u.object < 0 || size_t(u.object) >= manifest.objects.size()) continue;
    const auto& obj = manifest.objects[size_t(u.object)];
    switch (obj.kind) {
      case interfaces::ObjectKind::dense_weights:
      case interfaces::ObjectKind::embed_weights:
      case interfaces::ObjectKind::head_weights:
      case interfaces::ObjectKind::drafter_weights:
        dense_bytes += u.bytes;
        break;
      case interfaces::ObjectKind::expert_group:
        expert_bytes += u.bytes;
        expert_in_place_bytes += (u.read_in_place_bytes > 0 ? u.read_in_place_bytes : u.bytes);
        break;
      case interfaces::ObjectKind::kv_exact:
        kv_bytes += (u.read_in_place_bytes > 0 ? u.read_in_place_bytes : u.bytes);
        break;
      case interfaces::ObjectKind::kv_draft:
        kv_bytes += u.bytes;
        break;
      case interfaces::ObjectKind::row_result:
      case interfaces::ObjectKind::feature_tap:
        row_bytes += u.bytes;
        break;
      default:
        break;
    }
  }

  // Convert weight bytes to approximate parameter count (assuming ~0.6–1.0 B/param quantized average when exact
  // LayerWork is absent) so roofline compute scales accurately with rows x weight size.
  const double active_weight_bytes =
      double(dense_bytes) + (rows <= FLYX_MAX_ROWS ? double(expert_in_place_bytes) : double(expert_bytes));
  out.weight_read_bytes = active_weight_bytes;
  out.kv_read_bytes = double(kv_bytes);
  out.act_bytes = double(row_bytes);

  if (st.kind == interfaces::StepKind::embed) {
    out.compute_flops = double(rows) * 4096.0;  // table gather is bandwidth-bound
    out.launch_count = 1;
  } else if (st.kind == interfaces::StepKind::head) {
    // Head runs on 1 row in prefill, `rows` in decode; ~2 FLOPs per weight element.
    const double head_rows = (rows > FLYX_MAX_ROWS) ? 1.0 : double(rows);
    out.compute_flops = 2.0 * head_rows * (double(dense_bytes) * 1.25);
    out.launch_count = 2;
  } else {
    // Synthetic-manifest fallback (real models inject ExactStepWorkModel via PlanRequest::estimate_step_work):
    // scale KV attention FLOPs with effective context length when ctx_pos is provided.
    const double dense_params = double(dense_bytes) * 1.25;
    const double moe_eff_params = double(expert_bytes) * 1.6 * (rows > FLYX_MAX_ROWS ? 0.08 : 0.0625);
    const double gemm_flops = 2.0 * double(rows) * (dense_params + moe_eff_params);
    const double eff_ctx =
        (rows > FLYX_MAX_ROWS) ? (double(std::max<int64_t>(ctx_pos, 0)) + 0.5 * double(rows))
                               : double(std::max<int64_t>(ctx_pos, 1));
    const double kv_scale = (kv_bytes > 0) ? double(kv_bytes) : (eff_ctx * 512.0);
    const double attn_flops = (kv_bytes > 0 || ctx_pos > 0) ? (2.0 * double(rows) * kv_scale * 0.5) : 0.0;
    out.compute_flops = gemm_flops + attn_flops;
    out.attn_flops = attn_flops;
    out.launch_count = (expert_bytes > 0) ? 8 : 5;
  }
  return out;
}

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
  out->vmm = speeds.vmm;
  out->step_compute_ms.resize(manifest.steps.size(), 0.0);

  // Track cumulative chunk rows per visit so attention sees realistic context length.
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

  for (size_t s = 0; s < manifest.steps.size(); ++s) {
    const auto& st = manifest.steps[s];
    const int r = std::max(st.rows, 1);
    const int64_t ctx_pos =
        (st.chunk >= 0 && size_t(st.chunk) < chunk_base.size()) ? chunk_base[size_t(st.chunk)] : 0;
    const StepWorkEstimate w = work_fn ? work_fn(int(s), r, ctx_pos)
                                       : estimate_manifest_step_work(manifest, int(s), ctx_pos, nullptr);
    out->step_compute_ms[s] = speeds.price_step_compute_ms(w, r);
    ++out->stats.exact_stages;
  }
  return true;
}

}  // namespace flyx::plan
