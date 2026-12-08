// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Shared per-block-kind layer work formulas: each kind exactly once, used by
// every model. Llama and Qwen4Exp share the exact same GQA / FFN / etc.
// formulas through build_layer_work; their hooks only fill the shared
// LayerDims from their real built blocks and tensor weights.
#include "models/layer_work.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <string_view>
#include <vector>

#include "flyx/backend_abi.h"
#include "flyx/kv_storage.h"

namespace flyx::models {
namespace {

using interfaces::WorkStage;

double elem_bytes(flyx_dtype dtype) {
  // Block-quantized dtypes bill their logical per-element bytes from the
  // block geometry (include/flyx/backend_abi.h), matching SpeedTable::
  // dtype_bytes; dense dtypes use their element width.
  const int32_t values = flyx_block_values(int32_t(dtype));
  const int32_t bytes = flyx_block_bytes(int32_t(dtype));
  if (values > 0 && bytes > 0) return double(bytes) / double(values);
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
      return 0.5625;  // 4.5 bits: value bits plus amortized scales
    default:
      break;
  }
  return 2.0;
}

double resolved_or(double real, double derived) { return real >= 0 ? real : derived; }

std::string_view lookup_stage_kernel(const interfaces::LayerWorkInput& in, const char* id,
                                     const interfaces::LayerDims* dims = nullptr) {
  const auto& map = in.stage_kernels_ref ? *in.stage_kernels_ref : in.stage_kernels;
  auto find_key = [&](const char* key) -> std::string_view {
    for (const auto& [stage, kernel] : map) {
      if (stage == key && !kernel.empty()) return kernel;
    }
    return {};
  };
  const int r = in.shape.rows;
  if (std::string_view(id) == "attn_gpu") {
    const int qsa_budget =
        (dims && dims->qsa_keep > 0 && dims->qsa_group > 0) ? (dims->qsa_keep * dims->qsa_group) : 0;
    const bool qsa_sparse = qsa_budget > 0 && in.shape.context_pos > qsa_budget;
    if (qsa_sparse) {
      const std::string_view qk = find_key(r <= FLYX_MAX_ROWS ? "qsa_attn_gpu_decode" : "qsa_attn_gpu_prefill");
      if (!qk.empty()) return qk;
    }
    const std::string_view k = find_key(r <= FLYX_MAX_ROWS ? "attn_gpu_decode" : "attn_gpu_prefill");
    if (!k.empty()) return k;
  } else if (std::string_view(id) == "moe_gpu" || std::string_view(id) == "moe_router") {
    const int sw = in.shape.moe_prefill_min_rows > 0 ? std::max(FLYX_MAX_ROWS + 1, in.shape.moe_prefill_min_rows)
                                                     : (FLYX_MAX_ROWS + 1);
    const char* dec_key = (std::string_view(id) == "moe_gpu") ? "moe_gpu_decode" : "moe_router_decode";
    const char* pre_key = (std::string_view(id) == "moe_gpu") ? "moe_gpu_prefill" : "moe_router_prefill";
    const std::string_view k = find_key(r < sw ? dec_key : pre_key);
    if (!k.empty()) return k;
  } else if (std::string_view(id) == "moe_gpu_act") {
    const int sw = in.shape.moe_prefill_min_rows > 0 ? std::max(FLYX_MAX_ROWS + 1, in.shape.moe_prefill_min_rows)
                                                     : (FLYX_MAX_ROWS + 1);
    const std::string_view k = find_key(r < sw ? "moe_gpu_act_decode" : "moe_gpu_act_prefill");
    if (!k.empty()) return k;
  }
  return find_key(id);
}

int add_stage(interfaces::LayerWork& out, const interfaces::LayerWorkInput& in, const char* id, WorkStage::Device dev,
              double bytes, double flops, flyx_dtype prec, WorkStage::WorkAxis axis,
              std::vector<WorkStage>* stage_pool = nullptr, const interfaces::LayerDims* dims = nullptr) {
  const int idx = int(out.stages.size());
  if (stage_pool && !stage_pool->empty()) {
    // Match CPU stages with cpu_items-reserved pool entries and keep non-CPU
    // stages from consuming those slots, so PassPricerScratch only needs
    // cpu_items capacity on O(passes * layers) stages instead of every stage.
    size_t pick = stage_pool->size() - 1;
    const bool want_cpu = (dev == WorkStage::Device::cpu);
    const bool back_has_cpu = (*stage_pool)[pick].cpu_items.capacity() > 0;
    if (want_cpu != back_has_cpu) {
      for (size_t i = stage_pool->size(); i-- > 0;) {
        if (((*stage_pool)[i].cpu_items.capacity() > 0) == want_cpu) {
          pick = i;
          break;
        }
      }
      if (pick != stage_pool->size() - 1) {
        std::swap((*stage_pool)[pick], stage_pool->back());
      }
    }
    out.stages.push_back(std::move(stage_pool->back()));
    stage_pool->pop_back();
    WorkStage& s = out.stages.back();
    s.stage_id.assign(id);
    const std::string_view k = lookup_stage_kernel(in, id, dims);
    s.kernel.assign(k.data(), k.size());
    s.device = dev;
    s.precision = prec;
    s.bytes = bytes;
    s.flops = flops;
    s.pinned_host = true;
    s.needs_copy_start = false;
    s.needs_sync = false;
    s.waits_for_weight_buffer = false;
    s.releases_weight_buffer = false;
    s.waits_for_prev_layer_gpu = false;
    s.weight_buffer_slot = -1;
    s.waits_for_copy_slot = false;
    s.copy_ring_slot = -1;
    s.releases_copy_slot = false;
    s.copy_slot_release_mask = 0;
    s.needs_host_bounce = false;
    s.is_head_last_only = false;
    s.is_expert_hold_upload = false;
    s.expert_hold_slot = -1;
    s.releases_expert_hold = false;
    s.expert_hold_release_mask = 0;
    s.stable_merge_order = false;
    s.is_weight_upload_group = false;
    s.reads_prior_pass_kv = false;
    s.writes_kv_for_next_pass = false;
    s.cpu_items.clear();
    s.depends_on.clear();
    s.dims = {};
    s.work_axis = axis;
    return idx;
  }
  WorkStage s;
  s.stage_id = id;
  // Never copy stage_id into kernel: the actual kernel variant comes from the
  // model or backend (stage_kernels); unknown stays empty and cannot match.
  const std::string_view k = lookup_stage_kernel(in, id, dims);
  s.kernel.assign(k.data(), k.size());
  s.device = dev;
  s.precision = prec;
  s.bytes = bytes;
  s.flops = flops;
  s.work_axis = axis;
  out.stages.push_back(std::move(s));
  return idx;
}

int add_stage(WorkContext& ctx, const char* id, WorkStage::Device dev, double bytes, double flops, flyx_dtype prec,
              WorkStage::WorkAxis axis) {
  return add_stage(*ctx.out, *ctx.in, id, dev, bytes, flops, prec, axis, ctx.stage_pool, ctx.dims);
}

void chain_after(interfaces::LayerWork& out, int stage, int dep) {
  if (dep >= 0) out.stages[size_t(stage)].depends_on.push_back(dep);
}

// Linear search for the latest stage with an id (stages are unique per layer).
int stage_index_of(const interfaces::LayerWork& out, const char* id) {
  for (size_t i = out.stages.size(); i-- > 0;) {
    if (out.stages[i].stage_id == id) return int(i);
  }
  return -1;
}

}  // namespace

int work_weight_upload(WorkContext& ctx) {
  interfaces::LayerWork& out = *ctx.out;
  const interfaces::LayerWorkInput& in = *ctx.in;
  if (!in.placement.stream_weights) return -1;
  // Validated by build_layer_work: the L2-quoted sizes are engaged, never
  // synthesized from dimensions.
  int dep = -1;
  if (in.placement.weight_on_disk) {
    const double disk_bytes = *in.placement.disk_read_bytes;
    const int disk = add_stage(ctx, "weight_disk", WorkStage::Device::disk, disk_bytes, 0, in.shape.weight_dtype,
                               WorkStage::WorkAxis::bytes);
    out.stages[size_t(disk)].is_weight_upload_group = true;
    const double staging_bytes = *in.placement.host_staging_bytes;
    dep = add_stage(ctx, "weight_host_stage", WorkStage::Device::host_ram_stage, staging_bytes, 0,
                    in.shape.weight_dtype, WorkStage::WorkAxis::bytes);
    out.stages[size_t(dep)].is_weight_upload_group = true;
    chain_after(out, dep, disk);
  } else if (in.placement.weight_pageable_host && in.placement.host_staging_bytes.has_value() &&
             *in.placement.host_staging_bytes > 0.0) {
    dep = add_stage(ctx, "weight_host_bounce", WorkStage::Device::host_ram_stage, *in.placement.host_staging_bytes, 0,
                    in.shape.weight_dtype, WorkStage::WorkAxis::bytes);
    out.stages[size_t(dep)].is_weight_upload_group = true;
    out.stages[size_t(dep)].pinned_host = false;
    out.stages[size_t(dep)].weight_buffer_slot = in.placement.weight_buffer_slot;
    out.stages[size_t(dep)].needs_host_bounce = true;
  }
  auto upload = [&](const char* id, double bytes, bool pinned, bool acquire_buffer) {
    const int idx = add_stage(ctx, id, WorkStage::Device::pcie_h2d, bytes, 0, in.shape.weight_dtype,
                              WorkStage::WorkAxis::bytes);
    auto& stage = out.stages[size_t(idx)];
    stage.is_weight_upload_group = true;
    stage.pinned_host = pinned;
    stage.needs_copy_start = bytes > 0;
    stage.waits_for_weight_buffer = acquire_buffer;
    stage.weight_buffer_slot = in.placement.weight_buffer_slot;
    stage.needs_host_bounce = !pinned;
    chain_after(out, idx, dep);
    dep = idx;
  };
  const double total = *in.placement.weight_upload_bytes;
  if (const auto pageable = in.placement.weight_upload_pageable_bytes) {
    upload("weight_upload", total - *pageable, true, true);
    upload("weight_upload_pageable", *pageable, false, false);
  } else {
    upload("weight_upload", total, !in.placement.weight_pageable_host, true);
  }
  return dep;
}

int work_ple(WorkContext& ctx, int dep) {
  interfaces::LayerWork& out = *ctx.out;
  const interfaces::LayerWorkInput& in = *ctx.in;
  const interfaces::LayerDims& dims = *ctx.dims;
  if (!dims.has_ple || dims.ple_embed <= 0) return -1;
  const int r = in.shape.rows;
  // PLE is a token-ID lookup table: bill r rows of the table (never the
  // whole vocabulary table) plus key/value/conv weights and activations.
  const double table_bytes = dims.ple_table_row_bytes >= 0 ? double(r) * dims.ple_table_row_bytes : 0;
  const int ple = add_stage(ctx, "ple", WorkStage::Device::gpu,
                            table_bytes + (dims.ple_bytes >= 0 ? dims.ple_bytes : 0) +
                                2.0 * double(r) * double(dims.ple_embed) * ctx.cb,
                            2.0 * double(r) * double(dims.ple_embed), in.shape.compute_dtype,
                            WorkStage::WorkAxis::flops);
  out.stages[size_t(ple)].waits_for_prev_layer_gpu = true;
  chain_after(out, ple, dep);
  return ple;
}

int work_hc_mix(WorkContext& ctx, int dep, const char* id) {
  interfaces::LayerWork& out = *ctx.out;
  const interfaces::LayerWorkInput& in = *ctx.in;
  const interfaces::LayerDims& dims = *ctx.dims;
  if (!dims.hc) return -1;
  const int r = in.shape.rows;
  const double params = double(2 * dims.hc_rank * dims.hc_wide + dims.hc_streams * dims.hc_wide);
  const double w = resolved_or(dims.hc_mix_bytes, params * elem_bytes(in.shape.weight_dtype));
  const int mix = add_stage(ctx, id, WorkStage::Device::gpu,
                            w + 2.0 * double(r) * double(dims.hc_wide) * ctx.cb, 2.0 * double(r) * params,
                            in.shape.compute_dtype, WorkStage::WorkAxis::flops);
  out.stages[size_t(mix)].waits_for_prev_layer_gpu = true;
  chain_after(out, mix, dep);
  return mix;
}

int work_hc_scatter(WorkContext& ctx, int dep, const char* id) {
  interfaces::LayerWork& out = *ctx.out;
  const interfaces::LayerWorkInput& in = *ctx.in;
  const interfaces::LayerDims& dims = *ctx.dims;
  if (!dims.hc) return -1;
  const int r = in.shape.rows;
  const int scatter =
      add_stage(ctx, id, WorkStage::Device::gpu, 2.0 * double(r) * double(dims.hc_wide) * ctx.cb,
                2.0 * double(r) * double(dims.hc_wide) * double(dims.hc_streams), in.shape.compute_dtype,
                WorkStage::WorkAxis::flops);
  chain_after(out, scatter, dep);
  return scatter;
}

namespace {

// Shared attention traffic: per-row pair spans plus the host/PCIe and CPU
// partitions of the read range. QSA overrides the traffic model below.
struct AttnTraffic {
  double gpu_pairs = 0, cpu_pairs = 0;
  double host_read = 0, cpu_read_pos = 0;
};

void accum_gqa_pairs_closed_form(int64_t p, int64_t r, int64_t sw, int64_t cb_seg, int64_t ce_seg,
                                 double& gpu_pairs_out, double& cpu_pairs_out);

AttnTraffic gqa_traffic(const interfaces::LayerWorkInput& in, const interfaces::LayerDims& dims,
                        bool* invalid_out = nullptr, const char** error_out = nullptr) {
  AttnTraffic t;
  const int r = in.shape.rows;
  const int p = in.shape.context_pos;
  const int cb_seg = std::max(0, in.placement.cpu_kv_begin);
  const int ce_seg = std::max(cb_seg, in.placement.cpu_kv_end);
  // Scenario B switch (Sec 3 & Sec 9, first-principles): decode reads exact
  // [0, switch) in full; exact [switch, ctx) only via refine_fetch. Prefill
  // reads the cache, never the copy, so its exact stays full (no cap).
  // Fused decode is decode. INT32_MAX (or >= ctx) means exact everywhere.
  const bool is_decode = in.shape.decode_round || in.shape.fused_request_count > 0;
  const int64_t sw_pos =
      is_decode ? int64_t(std::max(0, in.placement.kv_full_precision_rows)) : int64_t(INT32_MAX);

  // Exact per-request fused_decode geometry: compute host KV reads and
  // sliding-window pair counts per request from each request's own context,
  // rows, and its session's per-layer gpu_kv_positions (zero heap allocs).
  // Backend strata phases (runner.cpp strata_phase): All (position >= switch)
  // reads copy only -- exact below the switch does NOT cross; None/Both read
  // exact below the switch. First-principles, no tuning.
  if (in.shape.fused_request_count > 0) {
    double host_formula = 0.0;
    double cpu_read_formula = 0.0;
    for (int k = 0; k < in.shape.fused_request_count; ++k) {
      const auto& req = in.shape.fused_requests[size_t(k)];
      if (req.rows <= 0 || req.context_pos < 0) continue;
      const int64_t rk = int64_t(req.rows);
      const int64_t pk = req.context_pos;
      const int64_t read_lo = dims.sliding_window > 0 ? std::max<int64_t>(0, pk + 1 - int64_t(dims.sliding_window)) : 0;
      const int64_t read_hi = pk + rk;
      const int64_t dev_pos = int64_t(std::max(0, req.gpu_kv_positions));
      const int64_t dev_hi = std::min(read_hi, dev_pos);
      const int64_t host_lo = std::max(read_lo, dev_hi);
      // All (pk >= switch): copy only, exact 0. None/Both: exact below switch.
      const int64_t exact_hi = (pk >= sw_pos) ? host_lo : std::min(read_hi, sw_pos);
      const int64_t exact_n = std::max<int64_t>(0, exact_hi - host_lo);
      const int64_t cpu_in_exact =
          std::max<int64_t>(0, std::min<int64_t>(exact_hi, ce_seg) - std::max<int64_t>(host_lo, cb_seg));
      const int64_t cpu_in_dev = std::max<int64_t>(0, std::min<int64_t>(dev_hi, ce_seg) - std::max<int64_t>(read_lo, cb_seg));
      const int64_t cpu_in_host = std::max<int64_t>(0, std::min<int64_t>(read_hi, ce_seg) - std::max<int64_t>(host_lo, cb_seg));
      const int q_tile = in.shape.attention_q_tile_rows > 0 ? in.shape.attention_q_tile_rows : req.rows;
      const double tiles = double((req.rows + q_tile - 1) / q_tile);
      host_formula += tiles * double(exact_n - cpu_in_exact);
      cpu_read_formula += double(cpu_in_dev + cpu_in_host);
      accum_gqa_pairs_closed_form(pk, rk, int64_t(dims.sliding_window), int64_t(cb_seg), int64_t(ce_seg), t.gpu_pairs,
                                  t.cpu_pairs);
    }
    if (in.placement.measured_gpu_pcie_kv_positions && *in.placement.measured_gpu_pcie_kv_positions >= 0) {
      t.host_read = *in.placement.measured_gpu_pcie_kv_positions;
    } else {
      t.host_read = host_formula;
    }
    if (in.placement.measured_cpu_positions && *in.placement.measured_cpu_positions >= 0) {
      t.cpu_read_pos = *in.placement.measured_cpu_positions;
    } else {
      t.cpu_read_pos = cpu_read_formula;
    }
    return t;
  }

  const int read_lo = dims.sliding_window > 0 ? std::max(0, p + 1 - dims.sliding_window) : 0;
  const int read_hi = p + r;
  const int dev_hi = std::min(read_hi, in.placement.gpu_kv_positions);
  const int host_lo = std::max(read_lo, dev_hi);
  // All (p >= switch): copy only, exact 0. None/Both: exact below the switch.
  // Backend strata_phase (runner.cpp): position >= switch => kStrataAll.
  const int64_t exact_hi =
      (is_decode && int64_t(p) >= sw_pos) ? int64_t(host_lo) : std::min<int64_t>(int64_t(read_hi), sw_pos);
  const int64_t exact_n = std::max<int64_t>(0, exact_hi - int64_t(host_lo));
  const int64_t cpu_in_exact =
      std::max<int64_t>(0, std::min<int64_t>(exact_hi, int64_t(ce_seg)) - std::max<int64_t>(int64_t(host_lo), int64_t(cb_seg)));
  const int cpu_in_dev = std::max(0, std::min(dev_hi, ce_seg) - std::max(read_lo, cb_seg));
  const int cpu_in_host = std::max(0, std::min(read_hi, ce_seg) - std::max(host_lo, cb_seg));
  // Host/PCIe and CPU physical KV partitions are computed independently: an
  // observation on one partition never skips, zeroes, or tags another.
  const int q_tile = in.shape.attention_q_tile_rows > 0 ? in.shape.attention_q_tile_rows : r;
  const double tiles = double((r + q_tile - 1) / q_tile);
  const double host_formula = tiles * double(exact_n - cpu_in_exact);
  if (in.placement.measured_gpu_pcie_kv_positions && *in.placement.measured_gpu_pcie_kv_positions >= 0) {
    t.host_read = *in.placement.measured_gpu_pcie_kv_positions;
  } else {
    t.host_read = host_formula;
  }
  if (in.placement.measured_cpu_positions && *in.placement.measured_cpu_positions >= 0) {
    t.cpu_read_pos = *in.placement.measured_cpu_positions;
  } else {
    t.cpu_read_pos = double(cpu_in_dev + cpu_in_host);
  }
  accum_gqa_pairs_closed_form(int64_t(p), int64_t(r), int64_t(dims.sliding_window), int64_t(cb_seg), int64_t(ce_seg),
                              t.gpu_pairs, t.cpu_pairs);
  return t;
}

// Hosted copy positions staged per pass (STRATA/AUTO, offload-plan.md Sec 3).
// Untiled (streams once per pass, not per tile), excluding the CPU-computed
// segment. Backend phases: All (position >= switch) stages the hosted copy
// from position 0 (Both: from switch), NEVER truncated by D (proof: 1 copy to
// device at D108544 saved 157 MB full prefix, not 98 MB hosted). D enters ONLY
// refinement fetches. Prefill (round=false) stages nothing. First-principles.
double hosted_copy_scan_positions(const interfaces::LayerWorkInput& in, int sliding_window) {
  if (!in.placement.has_host_kv_copy) return 0.0;
  const bool is_decode = in.shape.decode_round || in.shape.fused_request_count > 0;
  if (!is_decode) return 0.0;
  const int64_t sw_pos = int64_t(std::max(0, in.placement.kv_full_precision_rows));
  const int64_t cb = std::max<int64_t>(0, in.placement.cpu_kv_begin);
  const int64_t ce = std::max(cb, int64_t(in.placement.cpu_kv_end));
  auto copy_len = [&](int64_t lo, int64_t hi) -> double {
    double h = double(std::max<int64_t>(0, hi - lo));
    if (ce > cb) {
      h -= double(std::max<int64_t>(0, std::min(hi, ce) - std::max(lo, cb)));
    }
    return std::max(0.0, h);
  };
  if (in.shape.fused_request_count > 0) {
    double total = 0.0;
    for (int k = 0; k < in.shape.fused_request_count; ++k) {
      const auto& req = in.shape.fused_requests[size_t(k)];
      if (req.rows <= 0 || req.context_pos < 0) continue;
      const int64_t pk = req.context_pos;
      const int64_t rk = int64_t(req.rows);
      const int64_t span_end = pk + rk;
      if (span_end <= sw_pos) continue;  // None.
      if (pk < sw_pos) continue;  // Both: backend stages copies only in All.
      // All: full committed prefix from 0 (D-independent), unless the device
      // already covers the whole read span (all-resident, no staging).
      const int64_t dev_pos = int64_t(std::max(0, req.gpu_kv_positions));
      if (dev_pos >= span_end) continue;
      const int64_t read_lo =
          sliding_window > 0 ? std::max<int64_t>(0, pk + 1 - int64_t(sliding_window)) : 0;
      const int64_t lo = read_lo > 0 ? read_lo : 0;
      total += copy_len(lo, pk);
    }
    return total;
  }
  const int r = in.shape.rows;
  const int p = in.shape.context_pos;
  const int64_t span_end = int64_t(p) + int64_t(r);
  if (span_end <= sw_pos) return 0.0;  // None.
  if (int64_t(p) < sw_pos) return 0.0;  // Both: backend stages only in All.
  // All: full committed prefix from 0 (D-independent), unless all-resident.
  const int64_t dev_all = int64_t(std::max(0, in.placement.gpu_kv_positions));
  if (dev_all >= span_end) return 0.0;
  const int read_lo = sliding_window > 0 ? std::max(0, p + 1 - sliding_window) : 0;
  const int64_t lo = int64_t(read_lo) > 0 ? int64_t(read_lo) : 0;
  return copy_len(lo, int64_t(p));
}

int emit_attention_tail(WorkContext& ctx, int front, int index, const AttnTraffic& t, double kv_row) {
  interfaces::LayerWork& out = *ctx.out;
  const interfaces::LayerWorkInput& in = *ctx.in;
  const interfaces::LayerDims& dims = *ctx.dims;
  const int r = in.shape.rows;
  const int p = in.shape.context_pos;
  const int H = dims.hidden, nh = dims.n_heads, hd = dims.head_dim;
  const double cpu_pairs = t.cpu_pairs, gpu_pairs = t.gpu_pairs;
  const double host_kv_bytes = t.host_read * kv_row;
  const double cpu_pos = t.cpu_read_pos;

  int d2h = -1;
  if (cpu_pairs > 0) {
    d2h = add_stage(ctx, "attn_d2h", WorkStage::Device::pcie_d2h, double(r) * double(H) * ctx.cb, 0,
                    in.shape.compute_dtype, WorkStage::WorkAxis::bytes);
    out.stages[size_t(d2h)].needs_copy_start = true;
    out.stages[size_t(d2h)].depends_on.push_back(front);
  }
  int cpu = -1;
  if (cpu_pairs > 0) {
    cpu = add_stage(ctx, "attn_cpu", WorkStage::Device::cpu, double(cpu_pos) * kv_row,
                    4.0 * cpu_pairs * double(nh) * double(hd), in.shape.compute_dtype,
                    WorkStage::WorkAxis::attention_work);
    out.stages[size_t(cpu)].needs_sync = true;
    out.stages[size_t(cpu)].reads_prior_pass_kv = true;
    if (d2h >= 0) out.stages[size_t(cpu)].depends_on.push_back(d2h);
  }
  // Host-mapped KV the GPU reads over PCIe H2D.
  int kv_host = -1;
  if (host_kv_bytes > 0) {
    kv_host = add_stage(ctx, "kv_host_h2d", WorkStage::Device::pcie_h2d, host_kv_bytes, 0, in.shape.kv_dtype,
                        WorkStage::WorkAxis::bytes);
    out.stages[size_t(kv_host)].pinned_host = true;
    out.stages[size_t(kv_host)].needs_copy_start = true;
    out.stages[size_t(kv_host)].depends_on.push_back(front);
  }
  // Scenario B: the hosted low-bit copy scans through the copy ring ahead of
  // attention, in executor copy_plan order (backends/cuda/regions/plan.cpp
  // forward_nodes: per layer in node order, chunked over round-robin
  // copy-ring slots), then the exact refinement pairs fetch from home. Both
  // share the single H2D queue with streamed weights and host-KV reads
  // (stage_schedule t_h2d: one queue in real executor issue order).
  int copy_tail = -1;
  if (in.placement.has_host_kv_copy && in.placement.host_kv_copy_bytes_per_pos > 0.0) {
    const double scan_pos = hosted_copy_scan_positions(in, dims.sliding_window);
    const double scan_bytes = scan_pos * in.placement.host_kv_copy_bytes_per_pos;
    if (scan_bytes > 0.0) {
      const int chunks = std::max(1, in.placement.copy_chunks);
      const int slots = std::max(0, in.placement.copy_ring_slots);
      int prev_scan = -1;
      std::vector<int> scan_idx(size_t(std::max(1, chunks)), -1);
      for (int c = 0; c < chunks; ++c) {
        std::string chunk_id = "copy_stage_h2d";
        if (chunks > 1) {
          chunk_id += "_" + std::to_string(c);
        }
        int cs = add_stage(*ctx.out, *ctx.in, chunk_id.c_str(), WorkStage::Device::pcie_h2d,
                           scan_bytes / double(chunks), 0, in.shape.kv_dtype, WorkStage::WorkAxis::bytes,
                           ctx.stage_pool, ctx.dims);
        out.stages[size_t(cs)].pinned_host = true;
        out.stages[size_t(cs)].needs_copy_start = true;
        // Staged ahead, a chunk needs its ring slot and nothing of the layer's own work; a split round starts it
        // only when the layer's front has run.
        if (!in.placement.copy_staged_ahead) out.stages[size_t(cs)].depends_on.push_back(front);
        if (slots > 0) {
          // One ring mechanism, copy instance: the chunk waits for its
          // round-robin slot; the slot frees only when the scan consumes
          // it (released by the per-chunk scan stage below), NOT when the
          // upload finishes. Same-slot reuse across chunks is an explicit
          // edge (scan_{c-S} -> chunk_c), the ring mechanism in DAG form;
          // the scheduler's persistent RingSlots carry it across passes.
          out.stages[size_t(cs)].waits_for_copy_slot = true;
          out.stages[size_t(cs)].copy_ring_slot = c % slots;
          if (c >= slots && scan_idx[size_t(c - slots)] >= 0) {
            out.stages[size_t(cs)].depends_on.push_back(scan_idx[size_t(c - slots)]);
          }
        } else if (c > 0) {
          // No ring: serial executor issue order.
          out.stages[size_t(cs)].depends_on.push_back(cs - 1);
        }
        // Per-chunk scan marker: zero-work ordering stage releasing the
        // chunk's slot when the scan consumes it (the scan's real work stays
        // in attn_gpu, unchanged). The next scan and attn_gpu chain after it.
        std::string scan_id = "copy_scan";
        if (chunks > 1) {
          scan_id += "_" + std::to_string(c);
        }
        int sc = add_stage(ctx, scan_id.c_str(), WorkStage::Device::gpu, 0, 0, in.shape.compute_dtype,
                           WorkStage::WorkAxis::flops);
        out.stages[size_t(sc)].reads_prior_pass_kv = true;
        out.stages[size_t(sc)].depends_on.push_back(cs);
        if (prev_scan >= 0) out.stages[size_t(sc)].depends_on.push_back(prev_scan);
        if (slots > 0) {
          out.stages[size_t(sc)].releases_copy_slot = true;
          out.stages[size_t(sc)].copy_slot_release_mask = (1u << (c % slots));
        }
        scan_idx[size_t(c)] = sc;
        prev_scan = sc;
      }
      copy_tail = prev_scan;
      // Exact refinement pairs fetch from home (Sec 3 & Sec 9): the bound is
      // the shared backend selection evaluated at the pass's max read span,
      // and the pricer resolves the measured fetch mean where the backend
      // refine_fetches counter has >= 2 samples. Past the switch only
      // (span_end > switch); exact-everywhere fetches nothing. Small-transfer
      // pricing: transfers chunk the fetch bytes (alpha x transfers + bytes /
      // beta), placed in real executor issue order on the shared H2D queue.
      const auto& rsel = in.placement.refine_selection;
      if (rsel.denom > 0 && rsel.kv_heads > 0 && r > 0) {
        int64_t span_end = int64_t(p) + int64_t(r);
        if (in.shape.fused_request_count > 0) {
          span_end = 0;
          for (int k = 0; k < in.shape.fused_request_count; ++k) {
            const auto& req = in.shape.fused_requests[size_t(k)];
            if (req.rows > 0 && req.context_pos >= 0) {
              span_end = std::max(span_end, int64_t(req.context_pos) + int64_t(req.rows));
            }
          }
        }
        const int64_t sw_pos = int64_t(std::max(0, in.placement.kv_full_precision_rows));
        if (span_end > sw_pos) {
          const double selected_per_row = flyx::kv_storage::refine_selected_per_row(
              span_end, rsel.denom, rsel.least, rsel.recent, rsel.most, rsel.kv_heads);
        const double fetch_per_row = (in.placement.refine_fetch_per_row >= 0.0)
                                         ? std::min(in.placement.refine_fetch_per_row, selected_per_row)
                                         : selected_per_row;
        const double fetch_bytes = fetch_per_row * double(r) * kv_row;
        if (fetch_bytes > 0.0) {
          const int transfers = std::max(1, in.placement.refine_transfers_per_pass);
          int prev_fetch = (copy_tail >= 0) ? copy_tail : front;
          for (int t = 0; t < transfers; ++t) {
            std::string fetch_id = "refine_fetch_h2d";
            if (transfers > 1) fetch_id += "_" + std::to_string(t);
            int rf = add_stage(ctx, fetch_id.c_str(), WorkStage::Device::pcie_h2d, fetch_bytes / double(transfers),
                               0, in.shape.kv_dtype, WorkStage::WorkAxis::bytes);
            out.stages[size_t(rf)].pinned_host = true;
            out.stages[size_t(rf)].needs_copy_start = true;
            out.stages[size_t(rf)].depends_on.push_back(front);
            if (prev_fetch >= 0 && prev_fetch != front) out.stages[size_t(rf)].depends_on.push_back(prev_fetch);
            prev_fetch = rf;
          }
          copy_tail = prev_fetch;
        }
        }  // span_end > switch
      }
    }
  }
  int gpu = -1;
  if (gpu_pairs > 0 || cpu_pairs == 0) {
    // GPU compute stage carries its attention work axis w and Q/O activations only
    // (no modeled GPU VRAM KV read traffic).
    gpu = add_stage(ctx, "attn_gpu", WorkStage::Device::gpu, 2.0 * double(r) * double(H) * ctx.cb,
                    4.0 * gpu_pairs * double(nh) * double(hd), in.shape.compute_dtype,
                    WorkStage::WorkAxis::attention_work);
    out.stages[size_t(gpu)].reads_prior_pass_kv = true;
    out.stages[size_t(gpu)].depends_on.push_back(front);
    if (index >= 0) out.stages[size_t(gpu)].depends_on.push_back(index);
    if (kv_host >= 0) out.stages[size_t(gpu)].depends_on.push_back(kv_host);
    if (copy_tail >= 0) out.stages[size_t(gpu)].depends_on.push_back(copy_tail);
  }
  int h2d = -1, merge = -1;
  if (cpu_pairs > 0) {
    // The return carries the partial output plus the logsumexp/max merge state.
    h2d = add_stage(ctx, "attn_h2d", WorkStage::Device::pcie_h2d,
                    double(r) * double(H) * ctx.cb + 2.0 * double(r) * double(nh) * double(sizeof(float)), 0,
                    in.shape.compute_dtype, WorkStage::WorkAxis::bytes);
    out.stages[size_t(h2d)].needs_copy_start = true;
    if (cpu >= 0) out.stages[size_t(h2d)].depends_on.push_back(cpu);
    merge = add_stage(ctx, "attn_merge", WorkStage::Device::gpu, 2.0 * double(r) * double(H) * ctx.cb,
                      8.0 * double(r) * double(nh), in.shape.compute_dtype, WorkStage::WorkAxis::flops);
    out.stages[size_t(merge)].needs_sync = true;
    if (h2d >= 0) out.stages[size_t(merge)].depends_on.push_back(h2d);
    if (gpu >= 0) out.stages[size_t(merge)].depends_on.push_back(gpu);
  }
  return merge >= 0 ? merge : gpu >= 0 ? gpu : front;
}

double overlap_len(int a_lo, int a_hi, int b_lo, int b_hi) {
  return double(std::max(0, std::min(a_hi, b_hi) - std::max(a_lo, b_lo)));
}

double overlap_len64(int64_t a_lo, int64_t a_hi, int64_t b_lo, int64_t b_hi) {
  return double(std::max<int64_t>(0, std::min(a_hi, b_hi) - std::max(a_lo, b_lo)));
}

// Exact arithmetic sum of integers lo + (lo+1) + ... + hi (0 if hi < lo).
double sum_int_range(int64_t lo, int64_t hi) {
  if (hi < lo) return 0.0;
  const int64_t n = hi - lo + 1;
  return 0.5 * double(n) * double(lo + hi);
}

// Harmonic number H(n) = sum_{k=1..n} 1/k: exact direct sum for n < 64 and
// 6-term Euler-Maclaurin expansion (< 1 ULP double precision) for n >= 64.
double harmonic_number(int64_t n) {
  if (n <= 0) return 0.0;
  if (n < 64) {
    double s = 0.0;
    for (int64_t k = 1; k <= n; ++k) s += 1.0 / double(k);
    return s;
  }
  constexpr double kEulerGamma = 0.577215664901532860606512090082402431;
  const double dn = double(n);
  const double inv = 1.0 / dn;
  const double inv2 = inv * inv;
  return std::log(dn) + kEulerGamma + 0.5 * inv -
         inv2 * ((1.0 / 12.0) - inv2 * ((1.0 / 120.0) - inv2 * ((1.0 / 252.0) - inv2 * (1.0 / 240.0))));
}

// Closed-form O(1) piecewise arithmetic sum for causal / sliding-window GQA
// attention pairs over positions [p, p + r), split into GPU and CPU pairs.
// Exact match to summing each row i in [0, r) with zero per-row loop.
void accum_gqa_pairs_closed_form(int64_t p, int64_t r, int64_t sw, int64_t cb_seg, int64_t ce_seg,
                                 double& gpu_pairs_out, double& cpu_pairs_out) {
  if (r <= 0) return;
  const int64_t A = p + 1;
  const int64_t B = p + r;
  double total_span = 0.0;
  if (sw <= 0 || B <= sw) {
    total_span = sum_int_range(A, B);
  } else if (A >= sw) {
    total_span = double(r) * double(sw);
  } else {
    total_span = sum_int_range(A, sw - 1) + double(B - sw + 1) * double(sw);
  }
  if (cb_seg >= ce_seg) {
    gpu_pairs_out += total_span;
    return;
  }
  auto cpu_at = [sw, cb_seg, ce_seg](int64_t x) -> int64_t {
    const int64_t lo = (sw > 0) ? std::max<int64_t>(0, x - sw) : 0;
    return std::max<int64_t>(0, std::min(x, ce_seg) - std::max(lo, cb_seg));
  };
  int64_t cuts[8];
  int nc = 0;
  auto add_cut = [&](int64_t v) {
    if (v > A && v <= B) cuts[nc++] = v;
  };
  add_cut(cb_seg);
  add_cut(ce_seg);
  if (sw > 0) {
    add_cut(cb_seg + sw);
    add_cut(ce_seg + sw);
  }
  std::sort(cuts, cuts + nc);
  nc = int(std::unique(cuts, cuts + nc) - cuts);
  double cpu_sum = 0.0;
  int64_t cur = A;
  for (int i = 0; i <= nc; ++i) {
    const int64_t hi = (i < nc) ? (cuts[i] - 1) : B;
    if (cur <= hi) {
      const int64_t n = hi - cur + 1;
      cpu_sum += 0.5 * double(n) * double(cpu_at(cur) + cpu_at(hi));
      cur = hi + 1;
    }
  }
  cpu_pairs_out += cpu_sum;
  gpu_pairs_out += total_span - cpu_sum;
}

// Closed-form O(1) piecewise sum for QSA attention pairs over positions
// [p, p + r), splitting at sliding-window, sink, QSA token_budget, and CPU KV
// boundaries with zero per-row loops.
void accum_qsa_pairs_closed_form(int64_t p, int64_t r, int64_t sw, int64_t sink, int64_t keep, int64_t group,
                                 int64_t cb_seg, int64_t ce_seg, double& gpu_pairs_out, double& cpu_pairs_out,
                                 bool& modeled_pair_split_out) {
  if (r <= 0) return;
  const int64_t A = p + 1;
  const int64_t B = p + r;
  const int64_t budget_ns = keep * group;
  const int64_t budget = sink + budget_ns;
  const int64_t cap = (sw > 0) ? std::min(sw, budget) : budget;
  double total_pairs = 0.0;
  if (cap <= 0) {
    total_pairs = 0.0;
  } else if (B <= cap) {
    total_pairs = sum_int_range(A, B);
  } else if (A >= cap) {
    total_pairs = double(r) * double(cap);
  } else {
    total_pairs = sum_int_range(A, cap - 1) + double(B - cap + 1) * double(cap);
  }
  const int64_t min_win_lo = (sw > 0) ? std::max<int64_t>(0, A - sw) : 0;
  if (cb_seg >= ce_seg || ce_seg <= min_win_lo || cb_seg >= B) {
    gpu_pairs_out += total_pairs;
    return;
  }

  auto win_lo_at = [sw](int64_t x) -> int64_t { return (sw > 0) ? std::max<int64_t>(0, x - sw) : 0; };
  auto avail_at = [sw](int64_t x) -> int64_t { return (sw > 0) ? std::min(x, sw) : x; };
  auto sink_take_at = [sink, avail_at](int64_t x) -> int64_t { return std::min(sink, avail_at(x)); };
  auto nonsink_at = [avail_at, sink_take_at](int64_t x) -> int64_t { return avail_at(x) - sink_take_at(x); };
  auto cpu_sink_at = [cb_seg, ce_seg, win_lo_at, sink_take_at](int64_t x) -> double {
    const int64_t wl = win_lo_at(x);
    return overlap_len64(wl, wl + sink_take_at(x), cb_seg, ce_seg);
  };
  auto cpu_ns_at = [cb_seg, ce_seg, win_lo_at, sink_take_at](int64_t x) -> double {
    const int64_t wl = win_lo_at(x);
    return overlap_len64(wl + sink_take_at(x), x, cb_seg, ce_seg);
  };
  auto cpu_ns_scaled_at = [budget_ns, nonsink_at, cpu_ns_at](int64_t x) -> double {
    const int64_t ns = nonsink_at(x);
    if (ns <= 0) return 0.0;
    const int64_t sel = std::min(ns, budget_ns);
    return cpu_ns_at(x) * double(sel) / double(ns);
  };

  int64_t cuts[16];
  int nc = 0;
  auto add_cut = [&](int64_t v) {
    if (v > A && v <= B) cuts[nc++] = v;
  };
  add_cut(sink);
  add_cut(budget);
  add_cut(cb_seg);
  add_cut(ce_seg);
  add_cut(cb_seg - sink);
  add_cut(ce_seg - sink);
  if (sw > 0) {
    add_cut(sw);
    add_cut(cb_seg + sw);
    add_cut(ce_seg + sw);
    add_cut(cb_seg + sw - sink);
    add_cut(ce_seg + sw - sink);
  }
  std::sort(cuts, cuts + nc);
  nc = int(std::unique(cuts, cuts + nc) - cuts);

  double cpu_sum = 0.0;
  int64_t cur = A;
  for (int i = 0; i <= nc; ++i) {
    const int64_t hi = (i < nc) ? (cuts[i] - 1) : B;
    if (cur > hi) continue;
    const int64_t n = hi - cur + 1;
    // cpu_sink is strictly affine on [cur, hi].
    cpu_sum += 0.5 * double(n) * (cpu_sink_at(cur) + cpu_sink_at(hi));

    const int64_t ns_lo = nonsink_at(cur);
    const int64_t ns_hi = nonsink_at(hi);
    if (ns_hi > 0) {
      const double cns_lo = cpu_ns_at(cur);
      const double cns_hi = cpu_ns_at(hi);
      if (group > 0 && keep > 0 && (cns_lo > 0.0 || cns_hi > 0.0)) {
        modeled_pair_split_out = true;
      }
      if (cur == hi) {
        cpu_sum += cpu_ns_scaled_at(cur);
      } else if (ns_lo == ns_hi || ns_hi <= budget_ns) {
        // Either denominator is constant (x >= sw) or ratio is identically 1.0 (ns <= budget_ns):
        // cpu_ns_scaled is strictly affine on [cur, hi].
        cpu_sum += 0.5 * double(n) * (cpu_ns_scaled_at(cur) + cpu_ns_scaled_at(hi));
      } else {
        // Strictly increasing denominator nonsink(x) = x - sink > budget_ns with
        // affine numerator cpu_ns(x) = alpha * x + beta on [cur, hi].
        const double alpha = (cns_hi - cns_lo) / double(hi - cur);
        const double beta = cns_lo - alpha * double(cur);
        const double h_diff = harmonic_number(hi - sink) - harmonic_number(cur - sink - 1);
        cpu_sum += double(budget_ns) * (alpha * double(n) + (beta + alpha * double(sink)) * h_diff);
      }
    }
    cur = hi + 1;
  }
  cpu_pairs_out += cpu_sum;
  gpu_pairs_out += total_pairs - cpu_sum;
}

void emit_kv_writeback(WorkContext& ctx, int mixer_done, double kv_row) {
  interfaces::LayerWork& out = *ctx.out;
  const interfaces::LayerWorkInput& in = *ctx.in;
  const int r = in.shape.rows;
  double gpu_wb_bytes = 0.0;
  double host_wb_bytes = 0.0;

  if (in.shape.fused_request_count > 0) {
    // Two-state per-request fused KV write-back:
    // 1. Primary K/V write-back is ALWAYS split by each request's own
    //    (context_pos, rows, gpu_kv_positions) — never dropped or overridden
    //    by a batch-wide layer flag.
    // 2. Separate hosted KV copy (when mirror_kv_to_host is true) bills
    //    req.rows * req.host_copy_bytes_per_pos to host IN ADDITION TO the
    //    primary K/V write-back, refusing if the hosted copy byte width is missing.
    for (int k = 0; k < in.shape.fused_request_count; ++k) {
      const auto& req = in.shape.fused_requests[size_t(k)];
      if (req.rows <= 0 || req.context_pos < 0) continue;
      const int64_t pk = req.context_pos;
      const int64_t endk = pk + int64_t(req.rows);
      const int64_t dev_pos = int64_t(std::max(0, req.gpu_kv_positions));
      const int64_t split = std::clamp(dev_pos, pk, endk);
      gpu_wb_bytes += double(split - pk) * kv_row;
      host_wb_bytes += double(endk - split) * kv_row;
      if (req.mirror_kv_to_host) {
        if (!(req.host_copy_bytes_per_pos > 0.0)) {
          out.valid = false;
          out.error = "missing host_kv_copy_bytes_per_pos for mirrored/hosted KV copy";
          return;
        }
        host_wb_bytes += double(req.rows) * req.host_copy_bytes_per_pos;
      }
    }
  } else if (in.placement.has_host_kv_copy) {
    // Two-state single-request KV write-back: primary K/V split by
    // gpu_kv_positions + separate hosted KV copy billed from explicit width.
    if (!(in.placement.host_kv_copy_bytes_per_pos > 0.0)) {
      out.valid = false;
      out.error = "missing host_kv_copy_bytes_per_pos for mirrored/hosted KV copy";
      return;
    }
    const int64_t pk = in.shape.context_pos;
    const int64_t endk = pk + int64_t(r);
    const int64_t dev_pos = int64_t(std::max(0, in.placement.gpu_kv_positions));
    const int64_t split = std::clamp(dev_pos, pk, endk);
    gpu_wb_bytes = double(split - pk) * kv_row;
    host_wb_bytes = double(endk - split) * kv_row + double(r) * in.placement.host_kv_copy_bytes_per_pos;
  } else if (in.placement.write_kv_to_host) {
    host_wb_bytes = double(r) * kv_row;
  } else {
    const int64_t pk = in.shape.context_pos;
    const int64_t endk = pk + int64_t(r);
    const int64_t dev_pos = int64_t(std::max(0, in.placement.gpu_kv_positions));
    const int64_t split = std::clamp(dev_pos, pk, endk);
    gpu_wb_bytes = double(split - pk) * kv_row;
    host_wb_bytes = double(endk - split) * kv_row;
  }

  out.kv_writeback_bytes = gpu_wb_bytes + host_wb_bytes;
  out.kv_writeback_host_bytes = host_wb_bytes;
  if (host_wb_bytes > 0 && gpu_wb_bytes <= 0) {
    int wback = add_stage(ctx, "kv_writeback", WorkStage::Device::pcie_d2h, host_wb_bytes, 0, in.shape.kv_dtype,
                          WorkStage::WorkAxis::bytes);
    out.stages[size_t(wback)].writes_kv_for_next_pass = true;
    out.stages[size_t(wback)].needs_copy_start = true;
    out.stages[size_t(wback)].depends_on.push_back(mixer_done);
  } else if (host_wb_bytes > 0) {
    int wback_gpu = add_stage(ctx, "kv_writeback", WorkStage::Device::gpu, gpu_wb_bytes, 0, in.shape.kv_dtype,
                              WorkStage::WorkAxis::bytes);
    out.stages[size_t(wback_gpu)].writes_kv_for_next_pass = true;
    out.stages[size_t(wback_gpu)].depends_on.push_back(mixer_done);
    int wback_host = add_stage(ctx, "kv_writeback_host", WorkStage::Device::pcie_d2h, host_wb_bytes, 0,
                               in.shape.kv_dtype, WorkStage::WorkAxis::bytes);
    out.stages[size_t(wback_host)].writes_kv_for_next_pass = true;
    out.stages[size_t(wback_host)].needs_copy_start = true;
    out.stages[size_t(wback_host)].depends_on.push_back(mixer_done);
  } else {
    int wback = add_stage(ctx, "kv_writeback", WorkStage::Device::gpu, gpu_wb_bytes, 0, in.shape.kv_dtype,
                          WorkStage::WorkAxis::bytes);
    out.stages[size_t(wback)].writes_kv_for_next_pass = true;
    out.stages[size_t(wback)].depends_on.push_back(mixer_done);
  }
}

}  // namespace

int work_gqa_attention(WorkContext& ctx, int dep) {
  interfaces::LayerWork& out = *ctx.out;
  const interfaces::LayerWorkInput& in = *ctx.in;
  const interfaces::LayerDims& dims = *ctx.dims;
  const int r = in.shape.rows;
  const int H = dims.hidden, nh = dims.n_heads, nkv = dims.n_kv, hd = dims.head_dim;
  const double kv_row =
      in.placement.kv_bytes_per_pos > 0 ? in.placement.kv_bytes_per_pos : 2.0 * double(nkv) * double(hd) * ctx.kb;
  bool traffic_invalid = false;
  const char* traffic_err = nullptr;
  const AttnTraffic t = gqa_traffic(in, dims, &traffic_invalid, &traffic_err);
  if (traffic_invalid) {
    out.valid = false;
    out.error = traffic_err ? traffic_err : "invalid attention geometry";
    return -1;
  }
  out.gpu_attention_pairs = t.gpu_pairs;
  out.cpu_attention_pairs = t.cpu_pairs;
  out.gpu_pcie_kv_bytes = t.host_read * kv_row;
  out.cpu_ram_kv_bytes = t.cpu_read_pos * kv_row;
  // Both host/PCIe and CPU KV partitions carry independent tags: each is
  // measurement ONLY when that partition itself was observed.
  const bool gpu_host_measured =
      (in.placement.measured_gpu_pcie_kv_positions && *in.placement.measured_gpu_pcie_kv_positions >= 0);
  const bool cpu_measured =
      (in.placement.measured_cpu_positions && *in.placement.measured_cpu_positions >= 0);
  out.gpu_pcie_kv_counted_by =
      gpu_host_measured ? interfaces::BytesCountedBy::measurement : interfaces::BytesCountedBy::backend_formula;
  out.cpu_ram_kv_counted_by =
      cpu_measured ? interfaces::BytesCountedBy::measurement : interfaces::BytesCountedBy::backend_formula;
  if (out.gpu_pcie_kv_counted_by == interfaces::BytesCountedBy::measurement &&
      out.cpu_ram_kv_counted_by == interfaces::BytesCountedBy::measurement) {
    out.access_pattern_counted_by = interfaces::BytesCountedBy::measurement;
  } else {
    out.access_pattern_counted_by = interfaces::BytesCountedBy::backend_formula;
  }

  // Projection weights: the gate doubles q's rows where the block carries one.
  const int q_mul = (dims.attn_gate == FLYX_GATE_NONE) ? 1 : 2;
  const double qkv_params = double(H) * double(hd) * double(q_mul * nh + 2 * nkv);
  const double o_params = double(H) * double(nh) * double(hd);
  const double wb = elem_bytes(in.shape.weight_dtype);
  const double qkv_bytes = resolved_or(dims.attn_qkv_bytes, qkv_params * wb);
  const double o_bytes = resolved_or(dims.attn_o_bytes, o_params * wb);

  int front = add_stage(ctx, "attn_qkv", WorkStage::Device::gpu, qkv_bytes + 2.0 * double(r) * double(H) * ctx.cb,
                        2.0 * double(r) * qkv_params, in.shape.compute_dtype, WorkStage::WorkAxis::flops);
  out.stages[size_t(front)].waits_for_prev_layer_gpu = true;
  out.stages[size_t(front)].reads_prior_pass_kv = true;
  chain_after(out, front, dep);

  emit_attention_tail(ctx, front, -1, t, kv_row);
  // Output projection after the merge (or directly after the GPU segment):
  // the GPU follow-up that the attention merge feeds.
  int attn_o = add_stage(ctx, "attn_o", WorkStage::Device::gpu, o_bytes + 2.0 * double(r) * double(H) * ctx.cb,
                         2.0 * double(r) * o_params, in.shape.compute_dtype, WorkStage::WorkAxis::flops);
  // Re-resolve the tail: it is the merge where one exists, else the GPU
  // segment, else the front.
  int merge = stage_index_of(out, "attn_merge");
  int gpu = stage_index_of(out, "attn_gpu");
  if (merge >= 0) {
    out.stages[size_t(attn_o)].depends_on.push_back(merge);
  } else if (gpu >= 0) {
    out.stages[size_t(attn_o)].depends_on.push_back(gpu);
  } else {
    out.stages[size_t(attn_o)].depends_on.push_back(front);
  }
  const int mixer_done = attn_o;
  emit_kv_writeback(ctx, mixer_done, kv_row);
  return mixer_done;
}

int work_qsa_attention(WorkContext& ctx, int dep) {
  interfaces::LayerWork& out = *ctx.out;
  const interfaces::LayerWorkInput& in = *ctx.in;
  const interfaces::LayerDims& dims = *ctx.dims;
  const int r = in.shape.rows;
  const int p = in.shape.context_pos;
  const int H = dims.hidden, nh = dims.n_heads, nkv = dims.n_kv, hd = dims.head_dim;
  const int cb_seg = std::max(0, in.placement.cpu_kv_begin);
  const int ce_seg = std::max(cb_seg, in.placement.cpu_kv_end);
  const int sparse_cap = dims.qsa_sink + dims.qsa_keep * std::max(0, dims.qsa_group);
  const double kv_row =
      in.placement.kv_bytes_per_pos > 0 ? in.placement.kv_bytes_per_pos : 2.0 * double(nkv) * double(hd) * ctx.kb;

  // Per-row pairs actually read. QSA is NOT a recent contiguous window: sink
  // positions [0, sink_take) are ALWAYS read, and the non-sink range
  // [sink_take, pos + 1) selects sel_nonsink uniformly. lo = win_lo (0 with
  // no sliding window), never pos + 1 - span.
  double gpu_pairs = 0, cpu_pairs = 0;
  const int gpu_kv = in.placement.gpu_kv_positions;
  const int sink = std::max(0, dims.qsa_sink);
  const int keep = std::max(0, dims.qsa_keep);
  const int group = std::max(0, dims.qsa_group);
  const bool fused = in.shape.fused_request_count > 0;
  bool modeled_pair_split = false;

  if (fused) {
    for (int k = 0; k < in.shape.fused_request_count; ++k) {
      const auto& req = in.shape.fused_requests[size_t(k)];
      if (req.rows <= 0 || req.context_pos < 0) continue;
      accum_qsa_pairs_closed_form(req.context_pos, int64_t(req.rows), int64_t(dims.sliding_window), int64_t(sink),
                                  int64_t(keep), int64_t(group), int64_t(cb_seg), int64_t(ce_seg), gpu_pairs, cpu_pairs,
                                  modeled_pair_split);
    }
  } else {
    accum_qsa_pairs_closed_form(int64_t(p), int64_t(r), int64_t(dims.sliding_window), int64_t(sink), int64_t(keep),
                                int64_t(group), int64_t(cb_seg), int64_t(ce_seg), gpu_pairs, cpu_pairs,
                                modeled_pair_split);
  }
  (void)sparse_cap;
  out.gpu_attention_pairs = gpu_pairs;
  out.cpu_attention_pairs = cpu_pairs;

  // Per-tile QSA host-PCIe and CPU read partitions. The sink range [0,
  // sink_take) is partitioned directly; E_nonsink (the union-of-groups
  // estimate) is partitioned across [sink_take, avail) by exact host-PCIe /
  // CPU fractions. Host-PCIe and CPU partitions are computed independently:
  // an observation on one never skips, zeroes, or tags the other. Modeled GPU
  // VRAM read traffic is deleted; only real host/PCIe and CPU work remain.
  double host_read = 0, cpu_read_pos = 0;
  double union_host = 0, union_cpu = 0;
  double fallback_host = 0, fallback_cpu = 0;
  bool union_ran = false;

  auto accum_qsa_span = [&](int64_t span_p, int span_r, int64_t dev_pos) {
    const int64_t dev_clamped = std::max<int64_t>(0, dev_pos);
    const int q_tile = in.shape.attention_q_tile_rows > 0 ? in.shape.attention_q_tile_rows : span_r;
    if (group > 0) {
      // Fast O(1) short-circuit when all KV positions are on device and there is
      // no CPU KV segment: every tile contributes exact 0 host and 0 CPU reads.
      if (dev_clamped >= span_p + int64_t(span_r) && cb_seg >= ce_seg) {
        union_ran = true;
        return;
      }
      for (int t = 0; t < span_r; t += q_tile) {
        const int64_t c = span_p + int64_t(t);
        const int qn = std::min(q_tile, span_r - t);
        const int64_t avail = c + int64_t(qn);
        const int64_t snt = std::min<int64_t>(int64_t(sink), avail);
        const int64_t nonsink_len = avail - snt;
        const int64_t total_groups = (nonsink_len + int64_t(group) - 1) / int64_t(group);
        // Sink [0, snt) partitioned directly across CPU and host-PCIe.
        const double cpu_sink_t = overlap_len64(0, snt, int64_t(cb_seg), int64_t(ce_seg));
        const double host_sink_t = double(std::max<int64_t>(0, snt - dev_clamped)) -
                                   overlap_len64(dev_clamped, snt, int64_t(cb_seg), int64_t(ce_seg));
        double e_nonsink = 0;
        if (total_groups > 0 && keep > 0 && nonsink_len > 0) {
          const double keep_eff = double(std::min<int64_t>(int64_t(keep), total_groups));
          e_nonsink = std::min(double(nonsink_len),
                               double(total_groups) *
                                   (1.0 - std::pow(1.0 - keep_eff / double(total_groups), double(qn))) * double(group));
        }
        double cpu_frac = 0, host_frac = 0;
        if (nonsink_len > 0) {
          cpu_frac = overlap_len64(snt, avail, int64_t(cb_seg), int64_t(ce_seg)) / double(nonsink_len);
          const int64_t host_lo = std::max(snt, dev_clamped);
          const double host_non_cpu =
              std::max(0.0, double(std::max<int64_t>(0, avail - host_lo)) -
                                overlap_len64(host_lo, avail, int64_t(cb_seg), int64_t(ce_seg)));
          host_frac = std::max(0.0, host_non_cpu / double(nonsink_len));
        }
        union_cpu += cpu_sink_t + e_nonsink * cpu_frac;
        union_host += std::max(0.0, host_sink_t) + e_nonsink * host_frac;
      }
      union_ran = true;
    } else {
      const int64_t s = std::min<int64_t>(int64_t(sink), span_p + int64_t(span_r));
      const double tiles = double((span_r + q_tile - 1) / q_tile);
      fallback_host += tiles * double(std::max<int64_t>(0, s - dev_clamped));
      fallback_cpu += overlap_len64(span_p, span_p + int64_t(span_r), int64_t(cb_seg), int64_t(ce_seg)) +
                      overlap_len64(0, s, int64_t(cb_seg), int64_t(ce_seg));
    }
  };

  if (fused) {
    for (int k = 0; k < in.shape.fused_request_count; ++k) {
      const auto& req = in.shape.fused_requests[size_t(k)];
      if (req.rows <= 0 || req.context_pos < 0) continue;
      accum_qsa_span(req.context_pos, req.rows, int64_t(req.gpu_kv_positions));
    }
  } else {
    accum_qsa_span(int64_t(p), r, int64_t(gpu_kv));
  }
  const bool gpu_host_observed =
      (in.placement.measured_gpu_pcie_kv_positions && *in.placement.measured_gpu_pcie_kv_positions >= 0);
  const bool cpu_observed =
      (in.placement.measured_cpu_positions && *in.placement.measured_cpu_positions >= 0);
  // GPU-read host-RAM PCIe partition: observed ONLY via
  // measured_gpu_pcie_kv_positions, never conflated with measured_cpu_positions.
  if (gpu_host_observed) {
    host_read = *in.placement.measured_gpu_pcie_kv_positions;
  } else if (union_ran) {
    host_read = union_host;
  } else {
    host_read = fallback_host;
  }
  // CPU-read/computed partition: observed ONLY via measured_cpu_positions.
  if (cpu_observed) {
    cpu_read_pos = *in.placement.measured_cpu_positions;
  } else if (union_ran) {
    cpu_read_pos = union_cpu;
  } else {
    cpu_read_pos = fallback_cpu;
  }
  // Both host-PCIe and CPU physical partitions carry their own independent tag:
  // measurement ONLY when that partition itself was observed.
  if (gpu_host_observed) {
    out.gpu_pcie_kv_counted_by = interfaces::BytesCountedBy::measurement;
  } else if (union_ran) {
    out.gpu_pcie_kv_counted_by = interfaces::BytesCountedBy::estimate;
  } else {
    out.gpu_pcie_kv_counted_by = interfaces::BytesCountedBy::backend_formula;
  }
  if (cpu_observed) {
    out.cpu_ram_kv_counted_by = interfaces::BytesCountedBy::measurement;
  } else if (union_ran) {
    out.cpu_ram_kv_counted_by = interfaces::BytesCountedBy::estimate;
  } else {
    out.cpu_ram_kv_counted_by = interfaces::BytesCountedBy::backend_formula;
  }
  if (modeled_pair_split ||
      out.gpu_pcie_kv_counted_by == interfaces::BytesCountedBy::estimate ||
      out.cpu_ram_kv_counted_by == interfaces::BytesCountedBy::estimate) {
    out.access_pattern_counted_by = interfaces::BytesCountedBy::estimate;
  } else if (out.gpu_pcie_kv_counted_by == interfaces::BytesCountedBy::measurement &&
             out.cpu_ram_kv_counted_by == interfaces::BytesCountedBy::measurement) {
    out.access_pattern_counted_by = interfaces::BytesCountedBy::measurement;
  } else {
    out.access_pattern_counted_by = interfaces::BytesCountedBy::backend_formula;
  }
  out.gpu_pcie_kv_bytes = host_read * kv_row;
  out.cpu_ram_kv_bytes = cpu_read_pos * kv_row;
  AttnTraffic t;
  t.gpu_pairs = gpu_pairs;
  t.cpu_pairs = cpu_pairs;
  t.host_read = host_read;
  t.cpu_read_pos = cpu_read_pos;

  const int q_mul = (dims.attn_gate == FLYX_GATE_NONE) ? 1 : 2;  // the block's own gate flag, never hardcoded
  const double qkv_params = double(H) * double(hd) * double(q_mul * nh + 2 * nkv);
  const double o_params = double(H) * double(nh) * double(hd);
  const double wb = elem_bytes(in.shape.weight_dtype);
  const double qkv_bytes = resolved_or(dims.attn_qkv_bytes, qkv_params * wb);
  const double o_bytes = resolved_or(dims.attn_o_bytes, o_params * wb);
  const double index_bytes =
      resolved_or(dims.attn_index_bytes, (double(dims.qsa_index_heads) * double(dims.qsa_index_dim) * double(H) +
                                          double(dims.qsa_index_dim) * double(H)) *
                                             wb);

  int front = add_stage(ctx, "attn_qkv", WorkStage::Device::gpu, qkv_bytes + 2.0 * double(r) * double(H) * ctx.cb,
                        2.0 * double(r) * qkv_params, in.shape.compute_dtype, WorkStage::WorkAxis::flops);
  out.stages[size_t(front)].waits_for_prev_layer_gpu = true;
  out.stages[size_t(front)].reads_prior_pass_kv = true;
  chain_after(out, front, dep);

  // Indexer scoring from the layer's own per-layer compress ratio / indexer
  // fields: the sparse read waits for the scores.
  int index = -1;
  if (dims.qsa_index_heads > 0 && dims.qsa_index_dim > 0 && dims.qsa_group > 0) {
    const double index_flops =
        2.0 * double(r) * (double(dims.qsa_index_heads) * double(dims.qsa_index_dim) * double(H) +
                           double(dims.qsa_index_dim) * double(H)) +
        2.0 * double(r) * double(dims.qsa_index_heads) * double(dims.qsa_index_dim) *
            double(std::max(0, dims.qsa_keep) * std::max(0, dims.qsa_group));
    index = add_stage(ctx, "qsa_index", WorkStage::Device::gpu, index_bytes + 2.0 * double(r) * double(H) * ctx.cb,
                      index_flops, in.shape.compute_dtype, WorkStage::WorkAxis::flops);
    out.stages[size_t(index)].depends_on.push_back(front);
  }

  emit_attention_tail(ctx, front, index, t, kv_row);
  int attn_o = add_stage(ctx, "attn_o", WorkStage::Device::gpu, o_bytes + 2.0 * double(r) * double(H) * ctx.cb,
                         2.0 * double(r) * o_params, in.shape.compute_dtype, WorkStage::WorkAxis::flops);
  int merge = stage_index_of(out, "attn_merge");
  int gpu = stage_index_of(out, "attn_gpu");
  if (merge >= 0) {
    out.stages[size_t(attn_o)].depends_on.push_back(merge);
  } else if (gpu >= 0) {
    out.stages[size_t(attn_o)].depends_on.push_back(gpu);
  } else {
    out.stages[size_t(attn_o)].depends_on.push_back(front);
  }
  const int mixer_done = attn_o;
  emit_kv_writeback(ctx, mixer_done, kv_row);
  return mixer_done;
}

int work_gdn_mixer(WorkContext& ctx, int dep) {
  interfaces::LayerWork& out = *ctx.out;
  const interfaces::LayerWorkInput& in = *ctx.in;
  const interfaces::LayerDims& dims = *ctx.dims;
  const int r = in.shape.rows;
  const int H = dims.hidden;
  const int gnk = dims.gdn_nk, gnv = dims.gdn_nv, gdk = dims.gdn_dk, gdv = dims.gdn_dv, gconv = dims.gdn_conv;
  const int g_channels = 2 * gnk * gdk + gnv * gdv;
  const int g_v = gnv * gdv;
  const double wb = elem_bytes(in.shape.weight_dtype);
  // Projection (QKV+gate+beta+alpha, + input norm), conv1d, and output
  // (projection + output norm) bytes; the recurrent state is runtime.
  const double gdn_proj_params = double(g_channels * H + g_v * H + 2 * gnv * H);
  const double gdn_proj_bytes = resolved_or(dims.gdn_proj_bytes, gdn_proj_params * wb);
  const double gdn_conv_w = resolved_or(dims.gdn_conv_bytes, double(g_channels * gconv) * wb);
  const double gdn_out_bytes = resolved_or(dims.gdn_out_bytes, (double(H * g_v) + double(gdv)) * wb);
  const double state_elems = double(gnk) * double(gnv) * double(gdk) * double(gdv);

  int gqkv = add_stage(ctx, "gdn_qkv", WorkStage::Device::gpu, gdn_proj_bytes + 2.0 * double(r) * double(H) * ctx.cb,
                       2.0 * double(r) * gdn_proj_params, in.shape.compute_dtype, WorkStage::WorkAxis::flops);
  out.stages[size_t(gqkv)].waits_for_prev_layer_gpu = true;
  chain_after(out, gqkv, dep);
  int before_out = gqkv;
  const int gdn_round_max = in.shape.gdn_round_max_rows > 0
                                ? in.shape.gdn_round_max_rows
                                : (in.shape.gdn_round_max_rows < 0 ? 0 : FLYX_MAX_ROWS);
  if (r <= gdn_round_max && !lookup_stage_kernel(in, "gdn_round").empty()) {
    // Fused GDN decode launch (conv + prep + state update + gated norm execute as one GPU launch).
    const double round_bytes = gdn_conv_w + 2.0 * double(r) * double(g_channels) * double(gconv) * ctx.cb +
                               2.0 * double(r) * state_elems * double(sizeof(float));
    const double round_flops = 4.0 * double(r) * double(g_channels) * double(gconv) + 6.0 * double(r) * state_elems +
                               5.0 * double(r) * double(gnv) * double(gdv);
    int ground = add_stage(ctx, "gdn_round", WorkStage::Device::gpu, round_bytes, round_flops, in.shape.compute_dtype,
                           WorkStage::WorkAxis::flops);
    out.stages[size_t(ground)].depends_on.push_back(gqkv);
    before_out = ground;
  } else {
    int gconv_stage = add_stage(ctx, "gdn_conv", WorkStage::Device::gpu,
                                gdn_conv_w + 2.0 * double(r) * double(g_channels) * double(gconv) * ctx.cb,
                                4.0 * double(r) * double(g_channels) * double(gconv), in.shape.compute_dtype,
                                WorkStage::WorkAxis::flops);
    out.stages[size_t(gconv_stage)].depends_on.push_back(gqkv);
    int grec = add_stage(ctx, "gdn_recur", WorkStage::Device::gpu, 2.0 * double(r) * state_elems * double(sizeof(float)),
                         6.0 * double(r) * state_elems, in.shape.compute_dtype, WorkStage::WorkAxis::flops);
    out.stages[size_t(grec)].depends_on.push_back(gconv_stage);
    before_out = grec;
  }
  int gout = add_stage(ctx, "gdn_o", WorkStage::Device::gpu,
                       gdn_out_bytes + 2.0 * double(r) * double(g_v + H) * ctx.cb,
                       2.0 * double(r) * double(g_v) * double(H) +
                           (before_out == stage_index_of(out, "gdn_round")
                                ? 0.0
                                : 5.0 * double(r) * double(gnv) * double(gdv)),
                       in.shape.compute_dtype, WorkStage::WorkAxis::flops);
  out.stages[size_t(gout)].depends_on.push_back(before_out);
  // The recurrent mixer carries no KV cache: no kv_writeback stage, and
  // kv_writeback_bytes stays 0.
  return gout;
}

int work_dense_ffn(WorkContext& ctx, int dep) {
  interfaces::LayerWork& out = *ctx.out;
  const interfaces::LayerWorkInput& in = *ctx.in;
  const interfaces::LayerDims& dims = *ctx.dims;
  const int r = in.shape.rows;
  const int H = dims.hidden;
  const double wb = elem_bytes(in.shape.weight_dtype);
  const double ffn_bytes = resolved_or(dims.dense_ffn_bytes, 3.0 * double(H) * double(dims.inter) * wb);
  int ffn = add_stage(ctx, "ffn", WorkStage::Device::gpu,
                      ffn_bytes + 2.0 * double(r) * double(H) * ctx.cb + double(r) * double(dims.inter) * ctx.cb,
                      6.0 * double(r) * double(H) * double(dims.inter), in.shape.compute_dtype,
                      WorkStage::WorkAxis::flops);
  chain_after(out, ffn, dep);
  return ffn;
}

int work_moe_ffn(WorkContext& ctx, int dep) {
  interfaces::LayerWork& out = *ctx.out;
  const interfaces::LayerWorkInput& in = *ctx.in;
  const interfaces::LayerDims& dims = *ctx.dims;
  const int r = in.shape.rows;
  const int H = dims.hidden, E = dims.n_experts, topk = dims.top_k;
  const int EI = dims.expert_inter > 0 ? dims.expert_inter : dims.inter;
  const double wb = elem_bytes(in.shape.weight_dtype);
  // Validated by build_layer_work: either scalar MoE summary (Section 6 E[D]/E[T]
  // pricing path, residency validated once at BakedState build) or explicit
  // per-expert routing + disjoint residency (executor path building CpuWorkItem).
  const double router_params = double(H) * double(E);
  const double router_bytes = resolved_or(dims.moe_router_bytes, router_params * wb);
  const double expert_w_one =
      EI > 0 ? resolved_or(dims.moe_expert_one_bytes, 3.0 * double(H) * double(EI) * wb) : 0;
  const double shared_bytes =
      dims.shared_inter > 0 ? resolved_or(dims.moe_shared_bytes, 3.0 * double(H) * double(dims.shared_inter) * wb)
                            : 0;

  int router = add_stage(ctx, "moe_router", WorkStage::Device::gpu, router_bytes + 2.0 * double(r) * double(H) * ctx.cb,
                         2.0 * double(r) * router_params, in.shape.compute_dtype, WorkStage::WorkAxis::flops);
  chain_after(out, router, dep);

  double hot_rows = 0;
  double cold_rows = 0;
  double hot_bytes = 0;
  double hot_flops = 0;
  double cold_active_bytes = 0;
  double cold_active_flops = 0;
  int n_cold_total = 0;
  const bool use_scalar = in.scalar_experts.has_value();

  double cpu_frac = 0.0;
  if (in.placement.cold_path == interfaces::ColdExpertPath::cpu) {
    cpu_frac = 1.0;
  } else if (in.placement.cold_path == interfaces::ColdExpertPath::gpu_and_cpu) {
    cpu_frac = std::clamp(in.placement.cpu_cold_share.value_or(0.5), 0.0, 1.0);
  }

  std::array<char, 512> is_hot_stack{};
  std::vector<char> is_hot_heap;
  char* is_hot = is_hot_stack.data();
  if (use_scalar) {
    const auto& se = *in.scalar_experts;
    hot_rows = std::max(0.0, se.hot_rows);
    cold_rows = std::max(0.0, se.cold_rows);
    hot_bytes = std::max(0.0, se.hot_distinct) * expert_w_one;
    hot_flops = EI > 0 ? 6.0 * hot_rows * double(H) * double(EI) : 0.0;
    cold_active_bytes = std::max(0.0, se.cold_distinct) * expert_w_one;
    cold_active_flops = EI > 0 ? 6.0 * cold_rows * double(H) * double(EI) : 0.0;
    n_cold_total = std::max(0, E - se.resident_count);
  } else {
    const auto& got = in.expert_rows->rows_per_expert[size_t(in.layer_index)];
    out.rows_per_expert.assign(got.begin(), got.end());
    const auto& rows_e = out.rows_per_expert;
    if (E > int(is_hot_stack.size())) {
      is_hot_heap.assign(size_t(E), 0);
      is_hot = is_hot_heap.data();
    }
    for (int g : in.placement.gpu_experts) is_hot[size_t(g)] = 1;  // validated disjoint and complete above
    n_cold_total = int(in.placement.cold_expert_indices.size());
    for (int e = 0; e < E; ++e) {
      if (is_hot[size_t(e)]) {
        hot_rows += rows_e[size_t(e)];
        if (rows_e[size_t(e)] > 0) {
          hot_bytes += expert_w_one;
          hot_flops += EI > 0 ? 6.0 * rows_e[size_t(e)] * double(H) * double(EI) : 0.0;
        }
      } else {
        cold_rows += rows_e[size_t(e)];
        if (rows_e[size_t(e)] > 0) {
          cold_active_bytes += expert_w_one;
          cold_active_flops += EI > 0 ? 6.0 * rows_e[size_t(e)] * double(H) * double(EI) : 0.0;
        }
      }
    }
  }

  // Section 5 item c: exact pair, byte, and FLOP conservation between hot GPU,
  // cold GPU (mapped/staged), and cold CPU branches. On an all-hot route
  // (cold_rows == 0) both cold branches are empty.
  const double cpu_cold_rows = (cold_rows > 0) ? (cold_rows * cpu_frac) : 0.0;
  const double gpu_cold_rows = (cold_rows > 0) ? std::max(0.0, cold_rows - cpu_cold_rows) : 0.0;
  const double cpu_cold_bytes = (cold_rows > 0) ? (cold_active_bytes * cpu_frac) : 0.0;
  const double gpu_cold_bytes = (cold_rows > 0) ? std::max(0.0, cold_active_bytes - cpu_cold_bytes) : 0.0;
  const double cpu_cold_flops = (cold_rows > 0) ? (cold_active_flops * cpu_frac) : 0.0;
  const double gpu_cold_flops = (cold_rows > 0) ? std::max(0.0, cold_active_flops - cpu_cold_flops) : 0.0;

  out.moe_hot_pairs = hot_rows;
  out.moe_gpu_cold_pairs = gpu_cold_rows;
  out.moe_cpu_cold_pairs = cpu_cold_rows;
  out.moe_gpu_cold_bytes = gpu_cold_bytes;
  out.moe_cpu_cold_bytes = cpu_cold_bytes;
  out.cold_access_mode = in.placement.cold_access_mode;
  out.moe_cold_backing_pages = in.placement.cold_backing_pages;

  int moe_d2h = -1, moe_cpu = -1, moe_h2d = -1, moe_merge = -1, moe_gpu = -1;
  const bool has_cpu_branch = cpu_cold_rows > 0.0;
  if (has_cpu_branch) {
    const double mailbox_bytes = (in.placement.cold_path == interfaces::ColdExpertPath::gpu_and_cpu)
                                     ? (64.0 + cpu_cold_rows * double(sizeof(int32_t)))
                                     : 0.0;
    out.moe_mailbox_bytes = mailbox_bytes;
    moe_d2h = add_stage(ctx, "moe_d2h", WorkStage::Device::pcie_d2h,
                        cpu_cold_rows * double(H) * ctx.cb + mailbox_bytes, 0, in.shape.compute_dtype,
                        WorkStage::WorkAxis::bytes);
    out.stages[size_t(moe_d2h)].needs_copy_start = true;
    out.stages[size_t(moe_d2h)].depends_on.push_back(router);
    if (use_scalar) {
      moe_cpu = add_stage(ctx, "moe_cpu", WorkStage::Device::cpu, cpu_cold_bytes, cpu_cold_flops,
                          in.shape.compute_dtype, WorkStage::WorkAxis::flops);
    } else {
      moe_cpu = add_stage(ctx, "moe_cpu", WorkStage::Device::cpu, 0, 0, in.shape.compute_dtype,
                          WorkStage::WorkAxis::flops);
      const auto& rows_e = out.rows_per_expert;
      for (int e = 0; e < E; ++e) {
        if (is_hot[size_t(e)] || rows_e[size_t(e)] <= 0) continue;
        WorkStage::CpuWorkItem item;
        item.bytes = EI > 0 ? expert_w_one * cpu_frac : 0.0;
        item.flops = EI > 0 ? 6.0 * rows_e[size_t(e)] * cpu_frac * double(H) * double(EI) : 0.0;
        item.precision = in.shape.compute_dtype;
        out.stages[size_t(moe_cpu)].cpu_items.push_back(item);
        out.stages[size_t(moe_cpu)].bytes += item.bytes;
        out.stages[size_t(moe_cpu)].flops += item.flops;
      }
    }
    out.stages[size_t(moe_cpu)].needs_sync = true;
    out.stages[size_t(moe_cpu)].depends_on.push_back(moe_d2h);
    moe_h2d = add_stage(ctx, "moe_h2d", WorkStage::Device::pcie_h2d, cpu_cold_rows * double(H) * ctx.cb, 0,
                        in.shape.compute_dtype, WorkStage::WorkAxis::bytes);
    out.stages[size_t(moe_h2d)].needs_copy_start = true;
    out.stages[size_t(moe_h2d)].depends_on.push_back(moe_cpu);
  }

  // Section 5 item d: distinguish route-dependent gathers, direct mapped loads,
  // full staged projections (StagingRing<3> held across sub-passes before router),
  // and predicted prefetch.
  int moe_cold_h2d = -1;
  int moe_prefetch_h2d = -1;
  int moe_hold_gate = -1, moe_hold_up = -1, moe_hold_down = -1;
  const bool has_gpu_cold = (gpu_cold_rows > 0.0) &&
                            (gpu_cold_bytes > 0.0 ||
                             in.placement.cold_access_mode == interfaces::ColdExpertAccessMode::staged_projection_hold);
  if (has_gpu_cold) {
    switch (in.placement.cold_access_mode) {
      case interfaces::ColdExpertAccessMode::staged_projection_hold: {
        const double total_cold_w = double(std::max(0, n_cold_total)) * expert_w_one;
        const double gate_b = (in.placement.staged_gate_bytes >= 0.0)
                                  ? in.placement.staged_gate_bytes
                                  : (in.placement.separate_gate_up ? (total_cold_w / 3.0) : (total_cold_w * 2.0 / 3.0));
        const double up_b = in.placement.separate_gate_up
                                ? ((in.placement.staged_up_bytes >= 0.0) ? in.placement.staged_up_bytes
                                                                         : (total_cold_w / 3.0))
                                : 0.0;
        const double down_b = (in.placement.staged_down_bytes >= 0.0) ? in.placement.staged_down_bytes
                                                                      : (total_cold_w / 3.0);
        out.moe_staged_gate_bytes = gate_b;
        out.moe_staged_up_bytes = up_b;
        out.moe_staged_down_bytes = down_b;
        const bool held = in.placement.hold_cold_projections;
        if (gate_b > 0.0) {
          moe_hold_gate = add_stage(ctx, "moe_hold_gate", WorkStage::Device::pcie_h2d, gate_b, 0,
                                    in.shape.weight_dtype, WorkStage::WorkAxis::bytes);
          out.stages[size_t(moe_hold_gate)].pinned_host = true;
          out.stages[size_t(moe_hold_gate)].needs_copy_start = true;
          out.stages[size_t(moe_hold_gate)].is_expert_hold_upload = held;
          out.stages[size_t(moe_hold_gate)].is_weight_upload_group = held;
          out.stages[size_t(moe_hold_gate)].expert_hold_slot = 0;
          if (!held) out.stages[size_t(moe_hold_gate)].depends_on.push_back(router);
        }
        if (in.placement.separate_gate_up && up_b > 0.0) {
          moe_hold_up = add_stage(ctx, "moe_hold_up", WorkStage::Device::pcie_h2d, up_b, 0, in.shape.weight_dtype,
                                  WorkStage::WorkAxis::bytes);
          out.stages[size_t(moe_hold_up)].pinned_host = true;
          out.stages[size_t(moe_hold_up)].needs_copy_start = true;
          out.stages[size_t(moe_hold_up)].is_expert_hold_upload = held;
          out.stages[size_t(moe_hold_up)].is_weight_upload_group = held;
          out.stages[size_t(moe_hold_up)].expert_hold_slot = 2;
          if (!held) out.stages[size_t(moe_hold_up)].depends_on.push_back(router);
        }
        if (down_b > 0.0) {
          moe_hold_down = add_stage(ctx, "moe_hold_down", WorkStage::Device::pcie_h2d, down_b, 0,
                                    in.shape.weight_dtype, WorkStage::WorkAxis::bytes);
          out.stages[size_t(moe_hold_down)].pinned_host = true;
          out.stages[size_t(moe_hold_down)].needs_copy_start = true;
          out.stages[size_t(moe_hold_down)].is_expert_hold_upload = held;
          out.stages[size_t(moe_hold_down)].is_weight_upload_group = held;
          out.stages[size_t(moe_hold_down)].expert_hold_slot = 1;
          if (!held) out.stages[size_t(moe_hold_down)].depends_on.push_back(router);
        }
        break;
      }
      case interfaces::ColdExpertAccessMode::direct_mapped: {
        moe_cold_h2d = add_stage(ctx, "moe_direct_mapped", WorkStage::Device::pcie_h2d, gpu_cold_bytes, 0,
                                 in.shape.weight_dtype, WorkStage::WorkAxis::bytes);
        out.stages[size_t(moe_cold_h2d)].pinned_host = true;
        out.stages[size_t(moe_cold_h2d)].needs_copy_start = false;
        out.stages[size_t(moe_cold_h2d)].depends_on.push_back(router);
        break;
      }
      case interfaces::ColdExpertAccessMode::predicted_prefetch: {
        const double hit = std::clamp(in.placement.predicted_prefetch_hit_rate, 0.0, 1.0);
        const double pref_bytes = gpu_cold_bytes * hit;
        const double miss_bytes = std::max(0.0, gpu_cold_bytes - pref_bytes);
        if (pref_bytes > 0.0) {
          moe_prefetch_h2d = add_stage(ctx, "moe_prefetch_h2d", WorkStage::Device::pcie_h2d, pref_bytes, 0,
                                       in.shape.weight_dtype, WorkStage::WorkAxis::bytes);
          out.stages[size_t(moe_prefetch_h2d)].pinned_host = true;
          out.stages[size_t(moe_prefetch_h2d)].needs_copy_start = true;
          // Pre-router side-stream predicted prefetch: no dependency on router.
        }
        if (miss_bytes > 0.0) {
          moe_cold_h2d = add_stage(ctx, "moe_cold_h2d", WorkStage::Device::pcie_h2d, miss_bytes, 0,
                                   in.shape.weight_dtype, WorkStage::WorkAxis::bytes);
          out.stages[size_t(moe_cold_h2d)].pinned_host = true;
          out.stages[size_t(moe_cold_h2d)].needs_copy_start = true;
          out.stages[size_t(moe_cold_h2d)].depends_on.push_back(router);
        }
        break;
      }
      case interfaces::ColdExpertAccessMode::route_gather:
      default: {
        moe_cold_h2d = add_stage(ctx, "moe_cold_h2d", WorkStage::Device::pcie_h2d, gpu_cold_bytes, 0,
                                 in.shape.weight_dtype, WorkStage::WorkAxis::bytes);
        out.stages[size_t(moe_cold_h2d)].pinned_host = true;
        out.stages[size_t(moe_cold_h2d)].needs_copy_start = true;
        out.stages[size_t(moe_cold_h2d)].depends_on.push_back(router);
        break;
      }
    }
    moe_gpu = add_stage(ctx, "moe_gpu", WorkStage::Device::gpu,
                        hot_bytes + 2.0 * double(r) * double(H) * ctx.cb, hot_flops + gpu_cold_flops,
                        in.shape.compute_dtype, WorkStage::WorkAxis::flops);
    out.stages[size_t(moe_gpu)].depends_on.push_back(router);
    if (moe_cold_h2d >= 0) out.stages[size_t(moe_gpu)].depends_on.push_back(moe_cold_h2d);
    if (moe_prefetch_h2d >= 0) out.stages[size_t(moe_gpu)].depends_on.push_back(moe_prefetch_h2d);
    if (moe_hold_gate >= 0) out.stages[size_t(moe_gpu)].depends_on.push_back(moe_hold_gate);
    if (moe_hold_up >= 0) out.stages[size_t(moe_gpu)].depends_on.push_back(moe_hold_up);
    if (moe_hold_down >= 0) out.stages[size_t(moe_gpu)].depends_on.push_back(moe_hold_down);
    if (in.placement.cold_access_mode == interfaces::ColdExpertAccessMode::staged_projection_hold &&
        in.placement.hold_cold_projections) {
      out.stages[size_t(moe_gpu)].releases_expert_hold = true;
      out.stages[size_t(moe_gpu)].expert_hold_release_mask = in.placement.separate_gate_up ? 0x7u : 0x3u;
    }
  } else if (hot_flops > 0.0) {
    moe_gpu = add_stage(ctx, "moe_gpu", WorkStage::Device::gpu,
                        hot_bytes + 2.0 * double(r) * double(H) * ctx.cb, hot_flops, in.shape.compute_dtype,
                        WorkStage::WorkAxis::flops);
    out.stages[size_t(moe_gpu)].depends_on.push_back(router);
  } else {
    // Zero GPU expert work (hot_rows + gpu_cold_rows == 0): GPU only stages/moves
    // activations for CPU handoff. Declared as its own stage/scope on a bytes axis,
    // never a 0-FLOP point on moe_gpu's FLOP series (one stage, one axis).
    moe_gpu = add_stage(ctx, "moe_gpu_act", WorkStage::Device::gpu,
                        2.0 * double(r) * double(H) * ctx.cb, 0.0, in.shape.compute_dtype,
                        WorkStage::WorkAxis::bytes);
    out.stages[size_t(moe_gpu)].depends_on.push_back(router);
  }
  // The shared expert (present: shared_inter > 0) runs on the GPU over all rows.
  int moe_shared = -1;
  if (dims.shared_inter > 0) {
    moe_shared = add_stage(ctx, "moe_shared", WorkStage::Device::gpu,
                           shared_bytes + 2.0 * double(r) * double(H) * ctx.cb,
                           6.0 * double(r) * double(H) * double(dims.shared_inter), in.shape.compute_dtype,
                           WorkStage::WorkAxis::flops);
    out.stages[size_t(moe_shared)].depends_on.push_back(router);
  }
  if (has_cpu_branch) {
    moe_merge = add_stage(ctx, "moe_merge", WorkStage::Device::gpu, 2.0 * cpu_cold_rows * double(H) * ctx.cb,
                          2.0 * cpu_cold_rows * double(H), in.shape.compute_dtype, WorkStage::WorkAxis::flops);
    out.stages[size_t(moe_merge)].needs_sync = true;
    out.stages[size_t(moe_merge)].stable_merge_order = true;
    if (moe_h2d >= 0) out.stages[size_t(moe_merge)].depends_on.push_back(moe_h2d);
    if (moe_gpu >= 0) out.stages[size_t(moe_merge)].depends_on.push_back(moe_gpu);
    if (moe_shared >= 0) out.stages[size_t(moe_merge)].depends_on.push_back(moe_shared);
  }
  const int moe_done = moe_merge >= 0 ? moe_merge : moe_gpu;
  if (in.placement.stream_weights) {
    if (moe_done >= 0) out.stages[size_t(moe_done)].releases_weight_buffer = true;
    // The shared expert joins the same buffer pool: release with the rest.
    if (moe_shared >= 0 && moe_shared != moe_done) {
      out.stages[size_t(moe_shared)].releases_weight_buffer = true;
    }
  }
  (void)topk;
  return moe_done;
}

void build_layer_work_into(const interfaces::LayerWorkInput& in, const interfaces::LayerDims& dims,
                           interfaces::LayerWork& out, std::vector<interfaces::WorkStage>* stage_pool) {
  if (stage_pool) {
    for (auto& s : out.stages) stage_pool->push_back(std::move(s));
  }
  out.stages.clear();
  out.rows_per_expert.clear();
  out.gpu_attention_pairs = 0;
  out.cpu_attention_pairs = 0;
  out.kv_writeback_bytes = 0;
  out.kv_writeback_host_bytes = 0;
  out.gpu_pcie_kv_bytes = 0;
  out.cpu_ram_kv_bytes = 0;
  out.moe_hot_pairs = 0;
  out.moe_gpu_cold_pairs = 0;
  out.moe_cpu_cold_pairs = 0;
  out.moe_gpu_cold_bytes = 0;
  out.moe_cpu_cold_bytes = 0;
  out.moe_mailbox_bytes = 0;
  out.cold_access_mode = interfaces::ColdExpertAccessMode::route_gather;
  out.moe_staged_gate_bytes = 0;
  out.moe_staged_up_bytes = 0;
  out.moe_staged_down_bytes = 0;
  out.moe_cold_backing_pages = 0;
  out.valid = true;
  out.error.clear();
  out.routing_counted_by = interfaces::BytesCountedBy::backend_formula;
  out.access_pattern_counted_by = interfaces::BytesCountedBy::backend_formula;
  out.gpu_pcie_kv_counted_by = interfaces::BytesCountedBy::backend_formula;
  out.cpu_ram_kv_counted_by = interfaces::BytesCountedBy::backend_formula;
  out.layer_index = in.layer_index;
  out.rows = in.shape.rows;
  out.context_pos = in.shape.context_pos;
  const int r = in.shape.rows;
  const int p = in.shape.context_pos;
  if (r <= 0 || p < 0 || dims.hidden <= 0) {
    out.valid = false;
    out.error = "invalid model inputs: non-positive dims or empty shape";
    return;
  }
  const bool recurrent = dims.recurrent;
  if (recurrent) {
    if (dims.gdn_nk <= 0 || dims.gdn_nv <= 0 || dims.gdn_dk <= 0 || dims.gdn_dv <= 0 || dims.gdn_conv <= 0) {
      out.valid = false;
      out.error = "invalid model inputs: bad GDN geometry";
      return;
    }
  } else if (dims.n_heads <= 0 || dims.n_kv <= 0 || dims.head_dim <= 0 || dims.n_heads % dims.n_kv != 0) {
    out.valid = false;
    out.error = "invalid model inputs: bad attention geometry";
    return;
  }
  const bool moe = dims.n_experts > 0;
  if (moe && (dims.top_k <= 0 || dims.top_k > dims.n_experts)) {
    out.valid = false;
    out.error = "invalid model inputs: bad MoE geometry";
    return;
  }
  // Scenario B refinement selection inputs are explicit and non-negative.
  // denom == 0 (or kv_heads == 0) disables refinement (the copy alone);
  // negative values refuse. Fetches resolve per pass in the pricer.
  const auto& rsel = in.placement.refine_selection;
  if (rsel.denom < 0 || rsel.least < 0 || rsel.recent < 0 || rsel.most < 0 || rsel.kv_heads < 0 ||
      !std::isfinite(in.placement.refine_fetch_per_row) || in.placement.refine_fetch_per_row < -1.0 ||
      in.placement.refine_transfers_per_pass < 1) {
    out.valid = false;
    out.error = "invalid model inputs: bad refinement selection (denom, least, recent, most, heads, fetch)";
    return;
  }
  if (in.placement.copy_chunks < 1 || in.placement.copy_ring_slots < 0) {
    out.valid = false;
    out.error = "invalid model inputs: bad low-bit copy staging (chunks, ring slots)";
    return;
  }
  const int EI = dims.expert_inter > 0 ? dims.expert_inter : dims.inter;
  if (moe && EI <= 0 && dims.inter <= 0 && dims.shared_inter <= 0) {
    out.valid = false;
    out.error = "invalid model inputs: MoE layer without expert width";
    return;
  }
  // Transfer sizes are L2's, never synthesized: streaming without a quoted
  // upload (or a disk-resident layer without quoted disk/staging sizes)
  // refuses instead of guessing from dimensions.
  if (in.placement.stream_weights) {
    if (!in.placement.weight_upload_bytes || !(*in.placement.weight_upload_bytes >= 0)) {
      out.valid = false;
      out.error = "missing L2-quoted weight transfer bytes";
      return;
    }
    if (const auto pageable = in.placement.weight_upload_pageable_bytes;
        pageable && !(*pageable > 0 && *pageable < *in.placement.weight_upload_bytes)) {
      out.valid = false;
      out.error = "invalid L2-quoted mixed weight transfer bytes";
      return;
    }
    if (in.placement.weight_on_disk &&
        (!in.placement.disk_read_bytes || !(*in.placement.disk_read_bytes >= 0) || !in.placement.host_staging_bytes ||
         !(*in.placement.host_staging_bytes >= 0))) {
      out.valid = false;
      out.error = "missing L2-quoted weight transfer bytes";
      return;
    }
  }
  // MoE routing is required and tagged: either scalar (E[D], E[T]) pricing
  // summary (with resident counts validated once at BakedState build) or
  // explicit per-expert routing + disjoint residency for executor CpuWorkItems.
  if (moe) {
    if (in.scalar_experts.has_value()) {
      const auto& se = *in.scalar_experts;
      if (se.resident_count < 0 || se.resident_count > dims.n_experts || !std::isfinite(se.hot_distinct) ||
          se.hot_distinct < 0 || se.hot_distinct > double(se.resident_count) + 1e-9 || !std::isfinite(se.hot_rows) ||
          se.hot_rows < 0 || !std::isfinite(se.cold_distinct) || se.cold_distinct < 0 ||
          se.cold_distinct > double(dims.n_experts - se.resident_count) + 1e-9 || !std::isfinite(se.cold_rows) ||
          se.cold_rows < 0) {
        out.valid = false;
        out.error = "invalid scalar MoE routing summary";
        return;
      }
      out.routing_counted_by = se.counted_by;
    } else {
      if (!in.expert_rows) {
        out.valid = false;
        out.error = "missing MoE routing";
        return;
      }
      bool have_routing = false;
      if (in.layer_index >= 0 && size_t(in.layer_index) < in.expert_rows->rows_per_expert.size()) {
        const auto& got = in.expert_rows->rows_per_expert[size_t(in.layer_index)];
        if (got.size() == size_t(dims.n_experts)) have_routing = true;
      }
      if (!have_routing) {
        out.valid = false;
        out.error = "incomplete MoE routing";
        return;
      }
      const auto& got = in.expert_rows->rows_per_expert[size_t(in.layer_index)];
      for (double v : got) {
        if (!std::isfinite(v) || v < 0) {
          out.valid = false;
          out.error = "incomplete MoE routing";
          return;
        }
      }
      out.routing_counted_by = in.expert_rows->counted_by;
      // Expert residency is explicit, disjoint, and complete: never invented
      // from an even/odd default or an assumed path.
      std::array<char, 512> seen_stack{};
      std::vector<char> seen_heap;
      char* seen = seen_stack.data();
      if (dims.n_experts > int(seen_stack.size())) {
        seen_heap.assign(size_t(dims.n_experts), 0);
        seen = seen_heap.data();
      }
      for (int g : in.placement.gpu_experts) {
        if (g < 0 || g >= dims.n_experts || seen[size_t(g)]) {
          out.valid = false;
          out.error = "missing or incomplete L2 expert residency";
          return;
        }
        seen[size_t(g)] = 1;
      }
      for (int c : in.placement.cold_expert_indices) {
        if (c < 0 || c >= dims.n_experts || seen[size_t(c)]) {
          out.valid = false;
          out.error = "missing or incomplete L2 expert residency";
          return;
        }
        seen[size_t(c)] = 2;
      }
      for (int e = 0; e < dims.n_experts; ++e) {
        if (!seen[size_t(e)]) {
          out.valid = false;
          out.error = "missing or incomplete L2 expert residency";
          return;
        }
      }
    }
  }

  WorkContext ctx;
  ctx.out = &out;
  ctx.in = &in;
  ctx.dims = &dims;
  ctx.stage_pool = stage_pool;
  ctx.cb = elem_bytes(in.shape.compute_dtype);
  ctx.kb = elem_bytes(in.shape.kv_dtype);

  const int upload = work_weight_upload(ctx);
  int first = upload;
  const int ple = work_ple(ctx, first);
  if (ple >= 0) first = ple;
  // Unique stage ids per emission: the mixer and FFN mixes/scatters are
  // distinct stages, never a duplicated id.
  const int hc_mix = work_hc_mix(ctx, first, "hc_attn_mix");
  if (hc_mix >= 0) first = hc_mix;

  const bool qsa = !recurrent && (dims.qsa_sink > 0 || dims.qsa_keep > 0);
  int mixer_done = -1;
  if (recurrent) {
    mixer_done = work_gdn_mixer(ctx, first);
  } else if (qsa) {
    mixer_done = work_qsa_attention(ctx, first);
  } else {
    mixer_done = work_gqa_attention(ctx, first);
  }
  if (!out.valid) return;

  int after_mixer = mixer_done;
  if (dims.hc) {
    const int scatter = work_hc_scatter(ctx, after_mixer, "hc_attn_scatter");
    if (scatter >= 0) after_mixer = scatter;
    const int hc_ffn_mix = work_hc_mix(ctx, after_mixer, "hc_ffn_mix");
    if (hc_ffn_mix >= 0) after_mixer = hc_ffn_mix;
  }

  int ffn_done = -1;
  if (moe) {
    ffn_done = work_moe_ffn(ctx, after_mixer);
  } else {
    ffn_done = work_dense_ffn(ctx, after_mixer);
  }

  int tail_stage = ffn_done;
  if (dims.hc) {
    const int scatter = work_hc_scatter(ctx, ffn_done, "hc_ffn_scatter");
    if (in.placement.stream_weights && scatter >= 0) {
      // The buffer releases after the layer's last GPU use: clear the FFN's
      // release and hand it to the scatter.
      for (auto& s : out.stages) s.releases_weight_buffer = false;
      out.stages[size_t(scatter)].releases_weight_buffer = true;
    }
    if (scatter >= 0) tail_stage = scatter;
  } else if (in.placement.stream_weights && !moe && ffn_done >= 0) {
    out.stages[size_t(ffn_done)].releases_weight_buffer = true;
  }
  if (in.placement.has_head_last_only) {
    const int head = add_stage(ctx, "head_last", WorkStage::Device::gpu,
                               2.0 * double(r) * double(dims.hidden) * ctx.cb,
                               2.0 * double(r) * double(dims.hidden) * double(dims.hidden), in.shape.compute_dtype,
                               WorkStage::WorkAxis::flops);
    out.stages[size_t(head)].is_head_last_only = true;
    chain_after(out, head, tail_stage);
  }
  for (auto& s : out.stages) s.dims = dims;  // Fix 1: KernelScope compares LayerDims by struct equality
}

interfaces::LayerWork build_layer_work(const interfaces::LayerWorkInput& in, const interfaces::LayerDims& dims) {
  interfaces::LayerWork out;
  build_layer_work_into(in, dims, out, nullptr);
  return out;
}

interfaces::LayerWorkBranchPoints layer_work_branch_points(const interfaces::LayerDims& dims,
                                                             const interfaces::LayerPlacementInput& placement,
                                                             int rows_max, int64_t ctx_max) {
  interfaces::LayerWorkBranchPoints out;
  auto add_ctx = [&](int64_t c) {
    if (c >= 0 && c <= ctx_max) out.ctx_edges.push_back(c);
  };
  auto add_row = [&](int r) {
    if (r >= 1 && r <= rows_max) out.row_edges.push_back(r);
  };
  // KV device boundary: kv_host_h2d stage activates once p + r > gpu_kv_positions.
  if (!dims.recurrent && placement.gpu_kv_positions > 0 && placement.gpu_kv_positions <= ctx_max) {
    add_ctx(int64_t(placement.gpu_kv_positions));
    add_ctx(int64_t(placement.gpu_kv_positions) + 1);
  }
  // Sliding window boundary: attention span caps once pos + 1 > sliding_window.
  if (!dims.recurrent && dims.sliding_window > 0 && dims.sliding_window <= ctx_max) {
    add_ctx(int64_t(dims.sliding_window));
    add_ctx(int64_t(dims.sliding_window) + 1);
  }
  // CPU KV segment: attn_d2h / attn_cpu / attn_h2d / attn_merge activate over [cpu_kv_begin, cpu_kv_end).
  if (!dims.recurrent && placement.cpu_kv_end > placement.cpu_kv_begin) {
    add_ctx(int64_t(std::max(0, placement.cpu_kv_begin)));
    add_ctx(int64_t(std::max(0, placement.cpu_kv_end)));
    add_ctx(int64_t(std::max(0, placement.cpu_kv_end)) + 1);
  }
  // QSA sparse cap transitions.
  if (!dims.recurrent && (dims.qsa_sink > 0 || dims.qsa_keep > 0)) {
    if (dims.qsa_sink > 0) {
      add_ctx(int64_t(dims.qsa_sink));
      add_ctx(int64_t(dims.qsa_sink) + 1);
    }
    const int sparse_cap = dims.qsa_sink + dims.qsa_keep * std::max(0, dims.qsa_group);
    if (sparse_cap > 0) {
      add_ctx(int64_t(sparse_cap));
      add_ctx(int64_t(sparse_cap) + 1);
    }
  }
  // Decode-vs-prefill kernel threshold at FLYX_MAX_ROWS.
  if (rows_max > FLYX_MAX_ROWS) {
    add_row(FLYX_MAX_ROWS);
    add_row(FLYX_MAX_ROWS + 1);
  }
  std::sort(out.row_edges.begin(), out.row_edges.end());
  out.row_edges.erase(std::unique(out.row_edges.begin(), out.row_edges.end()), out.row_edges.end());
  std::sort(out.ctx_edges.begin(), out.ctx_edges.end());
  out.ctx_edges.erase(std::unique(out.ctx_edges.begin(), out.ctx_edges.end()), out.ctx_edges.end());
  return out;
}

}  // namespace flyx::models
