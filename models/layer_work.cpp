// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Shared per-block-kind layer work formulas: each kind exactly once, used by
// every model. Llama and Qwen4Exp share the exact same GQA / FFN / etc.
// formulas through build_layer_work; their hooks only fill the shared
// LayerDims from their real built blocks and tensor weights.
#include "models/layer_work.h"

#include <algorithm>
#include <cmath>
#include <cstdint>

#include "flyx/backend_abi.h"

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

std::string lookup_stage_kernel(const interfaces::LayerWorkInput& in, const char* id) {
  for (const auto& [stage, kernel] : in.stage_kernels) {
    if (stage == id) return kernel;
  }
  return {};
}

int add_stage(interfaces::LayerWork& out, const interfaces::LayerWorkInput& in, const char* id, WorkStage::Device dev,
              double bytes, double flops, flyx_dtype prec) {
  WorkStage s;
  s.stage_id = id;
  // Never copy stage_id into kernel: the actual kernel variant comes from the
  // model or backend (stage_kernels); unknown stays empty and cannot match.
  s.kernel = lookup_stage_kernel(in, id);
  s.device = dev;
  s.precision = prec;
  s.bytes = bytes;
  s.flops = flops;
  const int idx = int(out.stages.size());
  out.stages.push_back(std::move(s));
  return idx;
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
  int upload_idx = -1;
  if (in.placement.weight_on_disk) {
    const double disk_bytes = *in.placement.disk_read_bytes;
    const int disk = add_stage(out, in, "weight_disk", WorkStage::Device::disk, disk_bytes, 0, in.shape.weight_dtype);
    out.stages[size_t(disk)].is_weight_upload_group = true;
    const double staging_bytes = *in.placement.host_staging_bytes;
    const int staging =
        add_stage(out, in, "weight_host_stage", WorkStage::Device::host_ram_stage, staging_bytes, 0, in.shape.weight_dtype);
    out.stages[size_t(staging)].is_weight_upload_group = true;
    out.stages[size_t(staging)].depends_on.push_back(disk);
    const double up_bytes = *in.placement.weight_upload_bytes;
    upload_idx = add_stage(out, in, "weight_upload", WorkStage::Device::pcie_h2d, up_bytes, 0, in.shape.weight_dtype);
    out.stages[size_t(upload_idx)].is_weight_upload_group = true;
    out.stages[size_t(upload_idx)].pinned_host = !in.placement.weight_pageable_host;
    out.stages[size_t(upload_idx)].needs_copy_start = up_bytes > 0;
    out.stages[size_t(upload_idx)].waits_for_weight_buffer = true;
    out.stages[size_t(upload_idx)].depends_on.push_back(staging);
  } else {
    const double up_bytes = *in.placement.weight_upload_bytes;
    upload_idx = add_stage(out, in, "weight_upload", WorkStage::Device::pcie_h2d, up_bytes, 0, in.shape.weight_dtype);
    out.stages[size_t(upload_idx)].is_weight_upload_group = true;
    out.stages[size_t(upload_idx)].pinned_host = !in.placement.weight_pageable_host;
    out.stages[size_t(upload_idx)].needs_copy_start = up_bytes > 0;
    out.stages[size_t(upload_idx)].waits_for_weight_buffer = true;
  }
  return upload_idx;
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
  const int ple = add_stage(out, in, "ple", WorkStage::Device::gpu,
                            table_bytes + (dims.ple_bytes >= 0 ? dims.ple_bytes : 0) +
                                2.0 * double(r) * double(dims.ple_embed) * ctx.cb,
                            2.0 * double(r) * double(dims.ple_embed), in.shape.compute_dtype);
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
  const int mix = add_stage(out, in, id, WorkStage::Device::gpu,
                            w + 2.0 * double(r) * double(dims.hc_wide) * ctx.cb, 2.0 * double(r) * params,
                            in.shape.compute_dtype);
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
      add_stage(out, in, id, WorkStage::Device::gpu, 2.0 * double(r) * double(dims.hc_wide) * ctx.cb,
                2.0 * double(r) * double(dims.hc_wide) * double(dims.hc_streams), in.shape.compute_dtype);
  chain_after(out, scatter, dep);
  return scatter;
}

namespace {

// Shared attention traffic: per-row pair spans plus the device/host/CPU
// split of the read range. QSA overrides the traffic model below.
struct AttnTraffic {
  double gpu_pairs = 0, cpu_pairs = 0;
  int read_lo = 0, read_hi = 0;
  double device_read = 0, host_read = 0, cpu_read_pos = 0;
};

AttnTraffic gqa_traffic(const interfaces::LayerWorkInput& in, const interfaces::LayerDims& dims) {
  AttnTraffic t;
  const int r = in.shape.rows;
  const int p = in.shape.context_pos;
  const int cb_seg = std::max(0, in.placement.cpu_kv_begin);
  const int ce_seg = std::max(cb_seg, in.placement.cpu_kv_end);
  t.read_lo = dims.sliding_window > 0 ? std::max(0, p + 1 - dims.sliding_window) : 0;
  t.read_hi = p + r;
  const int distinct = std::max(0, t.read_hi - t.read_lo);
  const int dev_hi = std::min(t.read_hi, in.placement.gpu_kv_positions);
  const int dev_n = std::max(0, dev_hi - t.read_lo);
  const int host_n = distinct - dev_n;
  const int cpu_in_dev = std::max(0, std::min(dev_hi, ce_seg) - std::max(t.read_lo, cb_seg));
  const int cpu_in_host = std::max(0, std::min(t.read_hi, ce_seg) - std::max(dev_hi, cb_seg));
  // All three physical KV partitions are computed independently: an
  // observation on one partition never skips, zeroes, or tags another.
  const int q_tile = in.shape.attention_q_tile_rows > 0 ? in.shape.attention_q_tile_rows : r;
  const double tiles = double((r + q_tile - 1) / q_tile);
  const double device_formula = tiles * double(dev_n - cpu_in_dev);
  const double host_formula = tiles * double(host_n - cpu_in_host);
  if (in.placement.measured_tile_positions && *in.placement.measured_tile_positions >= 0) {
    t.device_read = *in.placement.measured_tile_positions;
  } else {
    t.device_read = device_formula;
  }
  if (in.placement.measured_gpu_host_positions && *in.placement.measured_gpu_host_positions >= 0) {
    t.host_read = *in.placement.measured_gpu_host_positions;
  } else {
    t.host_read = host_formula;
  }
  if (in.placement.measured_cpu_positions && *in.placement.measured_cpu_positions >= 0) {
    t.cpu_read_pos = *in.placement.measured_cpu_positions;
  } else {
    t.cpu_read_pos = double(cpu_in_dev + cpu_in_host);
  }
  for (int i = 0; i < r; ++i) {
    const int pos = p + i;
    int span = pos + 1;
    if (dims.sliding_window > 0) span = std::min(span, dims.sliding_window);
    const int lo = dims.sliding_window > 0 ? std::max(0, pos + 1 - dims.sliding_window) : 0;
    const int hi = pos + 1;
    const int cpu_n = std::max(0, std::min(hi, ce_seg) - std::max(lo, cb_seg));
    t.cpu_pairs += double(cpu_n);
    t.gpu_pairs += double(span - cpu_n);
  }
  return t;
}

int emit_attention_tail(WorkContext& ctx, int front, int index, const AttnTraffic& t, double kv_row) {
  interfaces::LayerWork& out = *ctx.out;
  const interfaces::LayerWorkInput& in = *ctx.in;
  const interfaces::LayerDims& dims = *ctx.dims;
  const int r = in.shape.rows;
  const int H = dims.hidden, nh = dims.n_heads, hd = dims.head_dim;
  const double cpu_pairs = t.cpu_pairs, gpu_pairs = t.gpu_pairs;
  const double tiled_gpu_kv = t.device_read * kv_row;
  const double host_kv_bytes = t.host_read * kv_row;
  const double cpu_pos = t.cpu_read_pos;

  int d2h = -1;
  if (cpu_pairs > 0) {
    d2h = add_stage(out, in, "attn_d2h", WorkStage::Device::pcie_d2h, double(r) * double(H) * ctx.cb, 0,
                    in.shape.compute_dtype);
    out.stages[size_t(d2h)].needs_copy_start = true;
    out.stages[size_t(d2h)].depends_on.push_back(front);
  }
  int cpu = -1;
  if (cpu_pairs > 0) {
    cpu = add_stage(out, in, "attn_cpu", WorkStage::Device::cpu, double(cpu_pos) * kv_row,
                    4.0 * cpu_pairs * double(nh) * double(hd), in.shape.compute_dtype);
    out.stages[size_t(cpu)].needs_sync = true;
    out.stages[size_t(cpu)].reads_prior_pass_kv = true;
    if (d2h >= 0) out.stages[size_t(cpu)].depends_on.push_back(d2h);
  }
  // Host-mapped KV the GPU reads over PCIe H2D.
  int kv_host = -1;
  if (host_kv_bytes > 0) {
    kv_host = add_stage(out, in, "kv_host_h2d", WorkStage::Device::pcie_h2d, host_kv_bytes, 0, in.shape.kv_dtype);
    out.stages[size_t(kv_host)].pinned_host = true;
    out.stages[size_t(kv_host)].needs_copy_start = true;
    out.stages[size_t(kv_host)].depends_on.push_back(front);
  }
  int gpu = -1;
  if (gpu_pairs > 0 || cpu_pairs == 0) {
    gpu = add_stage(out, in, "attn_gpu", WorkStage::Device::gpu, tiled_gpu_kv + 2.0 * double(r) * double(H) * ctx.cb,
                    4.0 * gpu_pairs * double(nh) * double(hd), in.shape.compute_dtype);
    out.stages[size_t(gpu)].reads_prior_pass_kv = true;
    out.stages[size_t(gpu)].depends_on.push_back(front);
    if (index >= 0) out.stages[size_t(gpu)].depends_on.push_back(index);
    if (kv_host >= 0) out.stages[size_t(gpu)].depends_on.push_back(kv_host);
  }
  int h2d = -1, merge = -1;
  if (cpu_pairs > 0) {
    // The return carries the partial output plus the logsumexp/max merge state.
    h2d = add_stage(out, in, "attn_h2d", WorkStage::Device::pcie_h2d,
                    double(r) * double(H) * ctx.cb + 2.0 * double(r) * double(nh) * double(sizeof(float)), 0,
                    in.shape.compute_dtype);
    out.stages[size_t(h2d)].needs_copy_start = true;
    if (cpu >= 0) out.stages[size_t(h2d)].depends_on.push_back(cpu);
    merge = add_stage(out, in, "attn_merge", WorkStage::Device::gpu, 2.0 * double(r) * double(H) * ctx.cb,
                      8.0 * double(r) * double(nh), in.shape.compute_dtype);
    out.stages[size_t(merge)].needs_sync = true;
    if (h2d >= 0) out.stages[size_t(merge)].depends_on.push_back(h2d);
    if (gpu >= 0) out.stages[size_t(merge)].depends_on.push_back(gpu);
  }
  return merge >= 0 ? merge : gpu >= 0 ? gpu : front;
}

double overlap_len(int a_lo, int a_hi, int b_lo, int b_hi) {
  return double(std::max(0, std::min(a_hi, b_hi) - std::max(a_lo, b_lo)));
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
  const AttnTraffic t = gqa_traffic(in, dims);
  out.gpu_attention_pairs = t.gpu_pairs;
  out.cpu_attention_pairs = t.cpu_pairs;
  out.gpu_vram_kv_bytes = t.device_read * kv_row;
  out.gpu_host_kv_bytes = t.host_read * kv_row;
  out.cpu_kv_read_bytes = t.cpu_read_pos * kv_row;
  // All three physical KV partitions carry independent tags: each is
  // measurement ONLY when that partition itself was observed.
  const bool dev_measured =
      (in.placement.measured_tile_positions && *in.placement.measured_tile_positions >= 0);
  const bool gpu_host_measured =
      (in.placement.measured_gpu_host_positions && *in.placement.measured_gpu_host_positions >= 0);
  const bool cpu_measured =
      (in.placement.measured_cpu_positions && *in.placement.measured_cpu_positions >= 0);
  out.device_access_counted_by =
      dev_measured ? interfaces::BytesCountedBy::measurement : interfaces::BytesCountedBy::backend_formula;
  out.host_access_counted_by =
      gpu_host_measured ? interfaces::BytesCountedBy::measurement : interfaces::BytesCountedBy::backend_formula;
  out.cpu_access_counted_by =
      cpu_measured ? interfaces::BytesCountedBy::measurement : interfaces::BytesCountedBy::backend_formula;
  if (out.device_access_counted_by == interfaces::BytesCountedBy::measurement &&
      out.host_access_counted_by == interfaces::BytesCountedBy::measurement &&
      out.cpu_access_counted_by == interfaces::BytesCountedBy::measurement) {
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

  int front = add_stage(out, in, "attn_qkv", WorkStage::Device::gpu, qkv_bytes + 2.0 * double(r) * double(H) * ctx.cb,
                        2.0 * double(r) * qkv_params, in.shape.compute_dtype);
  out.stages[size_t(front)].waits_for_prev_layer_gpu = true;
  out.stages[size_t(front)].reads_prior_pass_kv = true;
  chain_after(out, front, dep);

  emit_attention_tail(ctx, front, -1, t, kv_row);
  // Output projection after the merge (or directly after the GPU segment):
  // the GPU follow-up that the attention merge feeds.
  int attn_o = add_stage(out, in, "attn_o", WorkStage::Device::gpu, o_bytes + 2.0 * double(r) * double(H) * ctx.cb,
                         2.0 * double(r) * o_params, in.shape.compute_dtype);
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

  const double kv_new_bytes = double(r) * kv_row;
  out.kv_writeback_bytes = kv_new_bytes;
  int wback = add_stage(out, in, "kv_writeback", WorkStage::Device::gpu, kv_new_bytes, 0, in.shape.kv_dtype);
  out.stages[size_t(wback)].writes_kv_for_next_pass = true;
  if (in.placement.write_kv_to_host) {
    out.stages[size_t(wback)].device = WorkStage::Device::pcie_d2h;
    out.stages[size_t(wback)].needs_copy_start = kv_new_bytes > 0;
  }
  out.stages[size_t(wback)].depends_on.push_back(mixer_done);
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
  for (int i = 0; i < r; ++i) {
    const int pos = p + i;
    const int win_lo = dims.sliding_window > 0 ? std::max(0, pos + 1 - dims.sliding_window) : 0;
    int span = pos + 1 - win_lo;
    if (sparse_cap > 0) span = std::min(span, sparse_cap);
    const int sink_take = std::min(sink, pos + 1 - win_lo);
    const int nonsink = (pos + 1 - win_lo) - sink_take;
    const int sel_nonsink = std::min(nonsink, keep * group);
    const double pairs_row = double(sink_take + sel_nonsink);
    const double cpu_sink = double(std::max(0, std::min(sink_take, ce_seg) - std::max(0, cb_seg)));
    double cpu_n = cpu_sink;
    if (nonsink > 0) {
      cpu_n += double(std::max(0, std::min(pos + 1, ce_seg) - std::max(sink_take, cb_seg))) * double(sel_nonsink) /
               double(nonsink);
    }
    cpu_pairs += cpu_n;
    gpu_pairs += pairs_row - cpu_n;
  }
  out.gpu_attention_pairs = gpu_pairs;
  out.cpu_attention_pairs = cpu_pairs;

  // Per-tile distinct QSA read traffic. The sink range [0, sink_take) is
  // partitioned directly; E_nonsink (the union-of-groups estimate) is
  // partitioned across [sink_take, avail) by exact CPU / GPU-device /
  // GPU-host fractions. Device and host partitions are computed
  // independently: a device-only observation never skips or zeroes the host
  // computation (and vice versa). Device tags measurement only where its own
  // observation supplied it; host tags measurement only where its own
  // observation supplied it. The combined pattern is measurement only where
  // BOTH are measured.
  double device_read = 0, host_read = 0, cpu_read_pos = 0;
  // Union estimates computed independently of any observation (host side
  // never zeroed by a device-only observation).
  double union_device = 0, union_host = 0, union_cpu = 0;
  bool union_ran = false;
  if (group > 0) {
    const int q_tile = in.shape.attention_q_tile_rows > 0 ? in.shape.attention_q_tile_rows : r;
    for (int t = 0; t < r; t += q_tile) {
      const int c = p + t;
      const int qn = std::min(q_tile, r - t);
      const int avail = c + qn;
      const int snt = std::min(sink, avail);
      const int nonsink_len = avail - snt;
      const int total_groups = (nonsink_len + group - 1) / group;
      // Sink [0, snt) partitioned directly across CPU / device / host.
      const double cpu_sink_t = overlap_len(0, snt, cb_seg, ce_seg);
      const double dev_sink_t =
          overlap_len(0, snt, 0, gpu_kv) - overlap_len(0, std::min(snt, gpu_kv), cb_seg, ce_seg);
      const double host_sink_t = double(std::max(0, snt - std::max(0, gpu_kv))) -
                                 overlap_len(std::max(0, gpu_kv), snt, cb_seg, ce_seg);
      double e_nonsink = 0;
      if (total_groups > 0 && keep > 0 && nonsink_len > 0) {
        const double keep_eff = double(std::min(keep, total_groups));
        e_nonsink = std::min(double(nonsink_len),
                             double(total_groups) * (1.0 - std::pow(1.0 - keep_eff / double(total_groups), double(qn))) *
                                 double(group));
      }
      double cpu_frac = 0, dev_frac = 0;
      if (nonsink_len > 0) {
        cpu_frac = overlap_len(snt, avail, cb_seg, ce_seg) / double(nonsink_len);
        dev_frac = (overlap_len(snt, avail, 0, gpu_kv) -
                    overlap_len(snt, std::min(avail, gpu_kv), cb_seg, ce_seg)) /
                   double(nonsink_len);
      }
      const double host_frac = std::max(0.0, 1.0 - cpu_frac - dev_frac);
      union_cpu += cpu_sink_t + e_nonsink * cpu_frac;
      union_device += std::max(0.0, dev_sink_t) + e_nonsink * dev_frac;
      union_host += std::max(0.0, host_sink_t) + e_nonsink * host_frac;
    }
    union_ran = true;
  }
  const bool dev_observed =
      (in.placement.measured_tile_positions && *in.placement.measured_tile_positions >= 0);
  const bool gpu_host_observed =
      (in.placement.measured_gpu_host_positions && *in.placement.measured_gpu_host_positions >= 0);
  const bool cpu_observed =
      (in.placement.measured_cpu_positions && *in.placement.measured_cpu_positions >= 0);
  if (dev_observed) {
    device_read = *in.placement.measured_tile_positions;
  } else if (union_ran) {
    device_read = union_device;
  } else {
    // Degenerate QSA (group <= 0): reads are the sink prefix only, tiled.
    const int s = std::min(sink, p + r);
    const int q_tile = in.shape.attention_q_tile_rows > 0 ? in.shape.attention_q_tile_rows : r;
    const double tiles = double((r + q_tile - 1) / q_tile);
    device_read = tiles * overlap_len(0, s, 0, gpu_kv);
  }
  // GPU-read host-RAM PCIe partition: observed ONLY via
  // measured_gpu_host_positions, never conflated with measured_cpu_positions.
  if (gpu_host_observed) {
    host_read = *in.placement.measured_gpu_host_positions;
  } else if (union_ran) {
    host_read = union_host;
  } else {
    const int s = std::min(sink, p + r);
    const int q_tile = in.shape.attention_q_tile_rows > 0 ? in.shape.attention_q_tile_rows : r;
    const double tiles = double((r + q_tile - 1) / q_tile);
    host_read = tiles * double(std::max(0, s - std::max(0, gpu_kv)));
  }
  // CPU-read/computed partition: observed ONLY via measured_cpu_positions.
  if (cpu_observed) {
    cpu_read_pos = *in.placement.measured_cpu_positions;
  } else if (union_ran) {
    cpu_read_pos = union_cpu;
  } else {
    // No union estimate ran: model the CPU share from the pass span overlap.
    cpu_read_pos = overlap_len(p, p + r, cb_seg, ce_seg) + overlap_len(0, std::min(sink, p + r), cb_seg, ce_seg);
  }
  // Each of the three physical partitions has its own independent tag:
  // measurement ONLY when that partition itself was observed.
  if (dev_observed) {
    out.device_access_counted_by = interfaces::BytesCountedBy::measurement;
  } else if (union_ran) {
    out.device_access_counted_by = interfaces::BytesCountedBy::estimate;
  } else {
    out.device_access_counted_by = interfaces::BytesCountedBy::backend_formula;
  }
  if (gpu_host_observed) {
    out.host_access_counted_by = interfaces::BytesCountedBy::measurement;
  } else if (union_ran) {
    out.host_access_counted_by = interfaces::BytesCountedBy::estimate;
  } else {
    out.host_access_counted_by = interfaces::BytesCountedBy::backend_formula;
  }
  if (cpu_observed) {
    out.cpu_access_counted_by = interfaces::BytesCountedBy::measurement;
  } else if (union_ran) {
    out.cpu_access_counted_by = interfaces::BytesCountedBy::estimate;
  } else {
    out.cpu_access_counted_by = interfaces::BytesCountedBy::backend_formula;
  }
  // Modeled pair splits (CPU segment overlapping non-sink QSA positions where
  // uniform selection models cpu_pairs) stay estimates even if read traffic
  // partitions are observed.
  bool modeled_pair_split = false;
  if (group > 0 && keep > 0 && ce_seg > cb_seg) {
    for (int i = 0; i < r; ++i) {
      const int pos = p + i;
      const int win_lo = dims.sliding_window > 0 ? std::max(0, pos + 1 - dims.sliding_window) : 0;
      const int sink_take = std::min(sink, pos + 1 - win_lo);
      const int nonsink = (pos + 1 - win_lo) - sink_take;
      if (nonsink > 0 && std::min(pos + 1, ce_seg) > std::max(sink_take, cb_seg)) {
        modeled_pair_split = true;
        break;
      }
    }
  }
  if (modeled_pair_split ||
      out.device_access_counted_by == interfaces::BytesCountedBy::estimate ||
      out.host_access_counted_by == interfaces::BytesCountedBy::estimate ||
      out.cpu_access_counted_by == interfaces::BytesCountedBy::estimate) {
    out.access_pattern_counted_by = interfaces::BytesCountedBy::estimate;
  } else if (out.device_access_counted_by == interfaces::BytesCountedBy::measurement &&
             out.host_access_counted_by == interfaces::BytesCountedBy::measurement &&
             out.cpu_access_counted_by == interfaces::BytesCountedBy::measurement) {
    out.access_pattern_counted_by = interfaces::BytesCountedBy::measurement;
  } else {
    out.access_pattern_counted_by = interfaces::BytesCountedBy::backend_formula;
  }
  out.gpu_vram_kv_bytes = device_read * kv_row;
  out.gpu_host_kv_bytes = host_read * kv_row;
  out.cpu_kv_read_bytes = cpu_read_pos * kv_row;
  AttnTraffic t;
  t.gpu_pairs = gpu_pairs;
  t.cpu_pairs = cpu_pairs;
  t.read_lo = p;
  t.read_hi = p + r;
  t.device_read = device_read;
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

  int front = add_stage(out, in, "attn_qkv", WorkStage::Device::gpu, qkv_bytes + 2.0 * double(r) * double(H) * ctx.cb,
                        2.0 * double(r) * qkv_params, in.shape.compute_dtype);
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
    index = add_stage(out, in, "qsa_index", WorkStage::Device::gpu, index_bytes + 2.0 * double(r) * double(H) * ctx.cb,
                      index_flops, in.shape.compute_dtype);
    out.stages[size_t(index)].depends_on.push_back(front);
  }

  emit_attention_tail(ctx, front, index, t, kv_row);
  int attn_o = add_stage(out, in, "attn_o", WorkStage::Device::gpu, o_bytes + 2.0 * double(r) * double(H) * ctx.cb,
                         2.0 * double(r) * o_params, in.shape.compute_dtype);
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

  const double kv_new_bytes = double(r) * kv_row;
  out.kv_writeback_bytes = kv_new_bytes;
  int wback = add_stage(out, in, "kv_writeback", WorkStage::Device::gpu, kv_new_bytes, 0, in.shape.kv_dtype);
  out.stages[size_t(wback)].writes_kv_for_next_pass = true;
  if (in.placement.write_kv_to_host) {
    out.stages[size_t(wback)].device = WorkStage::Device::pcie_d2h;
    out.stages[size_t(wback)].needs_copy_start = kv_new_bytes > 0;
  }
  out.stages[size_t(wback)].depends_on.push_back(mixer_done);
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

  int gqkv = add_stage(out, in, "gdn_qkv", WorkStage::Device::gpu, gdn_proj_bytes + 2.0 * double(r) * double(H) * ctx.cb,
                       2.0 * double(r) * gdn_proj_params, in.shape.compute_dtype);
  out.stages[size_t(gqkv)].waits_for_prev_layer_gpu = true;
  chain_after(out, gqkv, dep);
  int gconv_stage = add_stage(out, in, "gdn_conv", WorkStage::Device::gpu,
                              gdn_conv_w + 2.0 * double(r) * double(g_channels) * double(gconv) * ctx.cb,
                              4.0 * double(r) * double(g_channels) * double(gconv), in.shape.compute_dtype);
  out.stages[size_t(gconv_stage)].depends_on.push_back(gqkv);
  int grec = add_stage(out, in, "gdn_recur", WorkStage::Device::gpu, 2.0 * double(r) * state_elems * double(sizeof(float)),
                       6.0 * double(r) * state_elems, in.shape.compute_dtype);
  out.stages[size_t(grec)].depends_on.push_back(gconv_stage);
  int gout = add_stage(out, in, "gdn_o", WorkStage::Device::gpu,
                       gdn_out_bytes + 2.0 * double(r) * double(g_v + H) * ctx.cb,
                       2.0 * double(r) * double(g_v) * double(H) + 5.0 * double(r) * double(gnv) * double(gdv),
                       in.shape.compute_dtype);
  out.stages[size_t(gout)].depends_on.push_back(grec);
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
  int ffn = add_stage(out, in, "ffn", WorkStage::Device::gpu,
                      ffn_bytes + 2.0 * double(r) * double(H) * ctx.cb + double(r) * double(dims.inter) * ctx.cb,
                      6.0 * double(r) * double(H) * double(dims.inter), in.shape.compute_dtype);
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
  // Validated by build_layer_work: routing present and complete, residency
  // explicit, disjoint, and covering 0..n_experts-1 (never invented).
  std::vector<double> rows_e(size_t(E), 0.0);
  const auto& got = in.expert_rows->rows_per_expert[size_t(in.layer_index)];
  rows_e.assign(got.begin(), got.end());
  out.rows_per_expert = rows_e;
  const double router_params = double(H) * double(E);
  const double router_bytes = resolved_or(dims.moe_router_bytes, router_params * wb);
  const double expert_w_one =
      EI > 0 ? resolved_or(dims.moe_expert_one_bytes, 3.0 * double(H) * double(EI) * wb) : 0;
  const double shared_bytes =
      dims.shared_inter > 0 ? resolved_or(dims.moe_shared_bytes, 3.0 * double(H) * double(dims.shared_inter) * wb)
                            : 0;

  int router = add_stage(out, in, "moe_router", WorkStage::Device::gpu, router_bytes + 2.0 * double(r) * double(H) * ctx.cb,
                         2.0 * double(r) * router_params, in.shape.compute_dtype);
  chain_after(out, router, dep);

  std::vector<char> is_hot(size_t(E), 0);
  for (int g : in.placement.gpu_experts) is_hot[size_t(g)] = 1;  // validated disjoint and complete above
  auto expert_hot = [&](int e) { return bool(is_hot[size_t(e)]); };
  double cold_rows = 0;
  for (int e = 0; e < E; ++e) {
    if (!expert_hot(e)) cold_rows += rows_e[size_t(e)];
  }
  const bool cold_on_cpu = cold_rows > 0 && in.placement.cold_path != interfaces::ColdExpertPath::gpu_reads_ram;

  int moe_d2h = -1, moe_cpu = -1, moe_h2d = -1, moe_merge = -1, moe_gpu = -1, moe_cold_h2d = -1;
  if (cold_on_cpu) {
    moe_d2h = add_stage(out, in, "moe_d2h", WorkStage::Device::pcie_d2h, cold_rows * double(H) * ctx.cb, 0,
                        in.shape.compute_dtype);
    out.stages[size_t(moe_d2h)].needs_copy_start = cold_rows > 0;
    out.stages[size_t(moe_d2h)].depends_on.push_back(router);
    moe_cpu = add_stage(out, in, "moe_cpu", WorkStage::Device::cpu, 0, 0, in.shape.compute_dtype);
    out.stages[size_t(moe_cpu)].needs_sync = true;
    out.stages[size_t(moe_cpu)].depends_on.push_back(moe_d2h);
    // One CPU item per cold expert: CPU compute ONLY (transfers and the
    // merge are the stages around it, never added here). Cold expert
    // weights live in host RAM and bill there, never on the device.
    for (int e = 0; e < E; ++e) {
      if (expert_hot(e) || rows_e[size_t(e)] <= 0) continue;
      WorkStage::CpuWorkItem item;
      item.bytes = EI > 0 ? expert_w_one : 0;
      item.flops = EI > 0 ? 6.0 * rows_e[size_t(e)] * double(H) * double(EI) : 0;
      item.precision = in.shape.compute_dtype;
      out.stages[size_t(moe_cpu)].cpu_items.push_back(item);
      out.stages[size_t(moe_cpu)].bytes += item.bytes;
      out.stages[size_t(moe_cpu)].flops += item.flops;
    }
    moe_h2d = add_stage(out, in, "moe_h2d", WorkStage::Device::pcie_h2d, cold_rows * double(H) * ctx.cb, 0,
                        in.shape.compute_dtype);
    out.stages[size_t(moe_h2d)].needs_copy_start = cold_rows > 0;
    out.stages[size_t(moe_h2d)].depends_on.push_back(moe_cpu);
  }
  // Hot experts on the GPU. Mapped cold experts (gpu_reads_ram): only active
  // experts (rows_e > 0) are read at all; their weights transfer over PCIe
  // H2D in moe_cold_h2d, and their FLOPs join moe_gpu without double-counting
  // the cold weight bytes as VRAM reads.
  {
    double hot_bytes = 0;
    double hot_flops = 0;
    for (int e = 0; e < E; ++e) {
      if (!expert_hot(e) || rows_e[size_t(e)] <= 0) continue;
      hot_bytes += expert_w_one;
      hot_flops += EI > 0 ? 6.0 * rows_e[size_t(e)] * double(H) * double(EI) : 0;
    }
    if (in.placement.cold_path == interfaces::ColdExpertPath::gpu_reads_ram) {
      double cold_active_bytes = 0;
      double cold_active_flops = 0;
      for (int e = 0; e < E; ++e) {
        if (is_hot[size_t(e)] || rows_e[size_t(e)] <= 0) continue;
        cold_active_bytes += expert_w_one;
        cold_active_flops += EI > 0 ? 6.0 * rows_e[size_t(e)] * double(H) * double(EI) : 0;
      }
      if (cold_active_bytes > 0) {
        moe_cold_h2d = add_stage(out, in, "moe_cold_h2d", WorkStage::Device::pcie_h2d, cold_active_bytes, 0,
                                 in.shape.weight_dtype);
        out.stages[size_t(moe_cold_h2d)].pinned_host = true;
        out.stages[size_t(moe_cold_h2d)].needs_copy_start = true;
        out.stages[size_t(moe_cold_h2d)].depends_on.push_back(router);
        moe_gpu = add_stage(out, in, "moe_gpu", WorkStage::Device::gpu,
                            hot_bytes + 2.0 * double(r) * double(H) * ctx.cb, hot_flops + cold_active_flops,
                            in.shape.compute_dtype);
        out.stages[size_t(moe_gpu)].depends_on.push_back(router);
        out.stages[size_t(moe_gpu)].depends_on.push_back(moe_cold_h2d);
      } else {
        moe_gpu = add_stage(out, in, "moe_gpu", WorkStage::Device::gpu,
                            hot_bytes + 2.0 * double(r) * double(H) * ctx.cb, hot_flops, in.shape.compute_dtype);
        out.stages[size_t(moe_gpu)].depends_on.push_back(router);
      }
    } else {
      moe_gpu = add_stage(out, in, "moe_gpu", WorkStage::Device::gpu,
                          hot_bytes + 2.0 * double(r) * double(H) * ctx.cb, hot_flops, in.shape.compute_dtype);
      out.stages[size_t(moe_gpu)].depends_on.push_back(router);
    }
  }
  // The shared expert (present: shared_inter > 0) runs on the GPU over all rows.
  int moe_shared = -1;
  if (dims.shared_inter > 0) {
    moe_shared = add_stage(out, in, "moe_shared", WorkStage::Device::gpu,
                           shared_bytes + 2.0 * double(r) * double(H) * ctx.cb,
                           6.0 * double(r) * double(H) * double(dims.shared_inter), in.shape.compute_dtype);
    out.stages[size_t(moe_shared)].depends_on.push_back(router);
  }
  if (cold_on_cpu) {
    moe_merge = add_stage(out, in, "moe_merge", WorkStage::Device::gpu, 2.0 * cold_rows * double(H) * ctx.cb,
                          2.0 * cold_rows * double(H), in.shape.compute_dtype);
    out.stages[size_t(moe_merge)].needs_sync = true;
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

interfaces::LayerWork build_layer_work(const interfaces::LayerWorkInput& in, const interfaces::LayerDims& dims) {
  interfaces::LayerWork out;
  out.layer_index = in.layer_index;
  out.rows = in.shape.rows;
  out.context_pos = in.shape.context_pos;
  const int r = in.shape.rows;
  const int p = in.shape.context_pos;
  if (r <= 0 || p < 0 || dims.hidden <= 0) {
    out.valid = false;
    out.error = "invalid model inputs: non-positive dims or empty shape";
    return out;
  }
  const bool recurrent = dims.recurrent;
  if (recurrent) {
    if (dims.gdn_nk <= 0 || dims.gdn_nv <= 0 || dims.gdn_dk <= 0 || dims.gdn_dv <= 0 || dims.gdn_conv <= 0) {
      out.valid = false;
      out.error = "invalid model inputs: bad GDN geometry";
      return out;
    }
  } else if (dims.n_heads <= 0 || dims.n_kv <= 0 || dims.head_dim <= 0 || dims.n_heads % dims.n_kv != 0) {
    out.valid = false;
    out.error = "invalid model inputs: bad attention geometry";
    return out;
  }
  const bool moe = dims.n_experts > 0;
  if (moe && (dims.top_k <= 0 || dims.top_k > dims.n_experts)) {
    out.valid = false;
    out.error = "invalid model inputs: bad MoE geometry";
    return out;
  }
  const int EI = dims.expert_inter > 0 ? dims.expert_inter : dims.inter;
  if (moe && EI <= 0 && dims.inter <= 0 && dims.shared_inter <= 0) {
    out.valid = false;
    out.error = "invalid model inputs: MoE layer without expert width";
    return out;
  }
  // Transfer sizes are L2's, never synthesized: streaming without a quoted
  // upload (or a disk-resident layer without quoted disk/staging sizes)
  // refuses instead of guessing from dimensions.
  if (in.placement.stream_weights) {
    if (!in.placement.weight_upload_bytes || !(*in.placement.weight_upload_bytes >= 0)) {
      out.valid = false;
      out.error = "missing L2-quoted weight transfer bytes";
      return out;
    }
    if (in.placement.weight_on_disk &&
        (!in.placement.disk_read_bytes || !(*in.placement.disk_read_bytes >= 0) || !in.placement.host_staging_bytes ||
         !(*in.placement.host_staging_bytes >= 0))) {
      out.valid = false;
      out.error = "missing L2-quoted weight transfer bytes";
      return out;
    }
  }
  // MoE routing is required and tagged: a MoE layer without routing data
  // refuses instead of assuming a uniform split.
  if (moe) {
    if (!in.expert_rows) {
      out.valid = false;
      out.error = "missing MoE routing";
      return out;
    }
    bool have_routing = false;
    if (in.layer_index >= 0 && size_t(in.layer_index) < in.expert_rows->rows_per_expert.size()) {
      const auto& got = in.expert_rows->rows_per_expert[size_t(in.layer_index)];
      if (got.size() == size_t(dims.n_experts)) have_routing = true;
    }
    if (!have_routing) {
      out.valid = false;
      out.error = "incomplete MoE routing";
      return out;
    }
    const auto& got = in.expert_rows->rows_per_expert[size_t(in.layer_index)];
    for (double v : got) {
      if (!std::isfinite(v) || v < 0) {
        out.valid = false;
        out.error = "incomplete MoE routing";
        return out;
      }
    }
    out.routing_counted_by = in.expert_rows->counted_by;
    // Expert residency is explicit, disjoint, and complete: never invented
    // from an even/odd default or an assumed path.
    std::vector<char> seen(size_t(dims.n_experts), 0);
    for (int g : in.placement.gpu_experts) {
      if (g < 0 || g >= dims.n_experts || seen[size_t(g)]) {
        out.valid = false;
        out.error = "missing or incomplete L2 expert residency";
        return out;
      }
      seen[size_t(g)] = 1;
    }
    for (int c : in.placement.cold_expert_indices) {
      if (c < 0 || c >= dims.n_experts || seen[size_t(c)]) {
        out.valid = false;
        out.error = "missing or incomplete L2 expert residency";
        return out;
      }
      seen[size_t(c)] = 2;
    }
    for (char v : seen) {
      if (!v) {
        out.valid = false;
        out.error = "missing or incomplete L2 expert residency";
        return out;
      }
    }
  }

  WorkContext ctx;
  ctx.out = &out;
  ctx.in = &in;
  ctx.dims = &dims;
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

  if (dims.hc) {
    const int scatter = work_hc_scatter(ctx, ffn_done, "hc_ffn_scatter");
    if (in.placement.stream_weights && scatter >= 0) {
      // The buffer releases after the layer's last GPU use: clear the FFN's
      // release and hand it to the scatter.
      for (auto& s : out.stages) s.releases_weight_buffer = false;
      out.stages[size_t(scatter)].releases_weight_buffer = true;
    }
    return out;
  }
  if (in.placement.stream_weights && !moe && ffn_done >= 0) {
    out.stages[size_t(ffn_done)].releases_weight_buffer = true;
  }
  return out;
}

}  // namespace flyx::models
