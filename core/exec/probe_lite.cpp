// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/exec/probe_lite.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <thread>
#include <vector>

#include "core/os/log.h"
#include "core/os/os.h"

namespace flyx::exec {
namespace {

// Fast striped CPU pageable -> pinned copy probe (128 MiB x 2 median, ~15-20 ms on DDR5; large enough to exceed L3).
double measure_cpu_stage_rate(const flyx_backend_api* api, size_t n_threads) {
  if (!api || !api->host_alloc || !api->host_free) return 0.0;
  constexpr size_t kProbeBytes = size_t(128) << 20;
  constexpr size_t kAlign = 4096;
  std::vector<uint8_t> src(kProbeBytes, uint8_t{0x5A});
  void* dst_raw = api->host_alloc(kProbeBytes);
  if (!dst_raw) return 0.0;
  auto* dst = static_cast<uint8_t*>(dst_raw);
  std::memset(dst, 0, kProbeBytes);

  auto run_copy = [&]() {
    if (n_threads <= 1) {
      std::memcpy(dst, src.data(), kProbeBytes);
      return;
    }
    const size_t raw_chunk = (kProbeBytes + n_threads - 1) / n_threads;
    const size_t stripe = ((raw_chunk + kAlign - 1) / kAlign) * kAlign;
    std::vector<std::thread> workers;
    workers.reserve(n_threads - 1);
    for (size_t tid = 1; tid < n_threads; ++tid) {
      workers.emplace_back([&, tid] {
        const size_t lo = std::min(tid * stripe, kProbeBytes);
        const size_t hi = (tid + 1 == n_threads) ? kProbeBytes : std::min(lo + stripe, kProbeBytes);
        if (hi > lo) std::memcpy(dst + lo, src.data() + lo, hi - lo);
      });
    }
    const size_t hi0 = std::min(stripe, kProbeBytes);
    if (hi0 > 0) std::memcpy(dst, src.data(), hi0);
    for (auto& w : workers) w.join();
  };

  run_copy();  // 1 warm-up pass
  double samples[2] = {};
  for (int i = 0; i < 2; ++i) {
    const double t0 = os::now_ms();
    run_copy();
    samples[i] = std::max(1e-6, os::now_ms() - t0);
  }
  api->host_free(dst_raw);
  const double avg_ms = 0.5 * (samples[0] + samples[1]);
  return double(kProbeBytes) / avg_ms;
}

// Compute active decode weight bytes, total unique weight bytes, and rough wide-pass FLOPs from flyx_model_desc.
void model_weight_and_flop_summary(const interfaces::Model* model, double* out_active_decode_bytes,
                                   double* out_flops_per_row, uint64_t* out_total_weight_bytes) {
  double dec_bytes = 0.0;
  double flops_per_row = 0.0;
  uint64_t total_weights = 0;
  if (!model) {
    *out_active_decode_bytes = 0.0;
    *out_flops_per_row = 0.0;
    if (out_total_weight_bytes) *out_total_weight_bytes = 0;
    return;
  }
  const flyx_model_desc& d = model->desc();
  auto wbytes = [&](int w) -> double {
    if (w < 0 || w >= d.n_weights || !d.weights[w].t) return 0.0;
    double b = double(d.weights[w].t->nbytes);
    if (d.weights[w].scale) b += double(d.weights[w].scale->nbytes);
    if (d.weights[w].scale2) b += double(d.weights[w].scale2->nbytes);
    return b;
  };
  for (int32_t w = 0; w < d.n_weights; ++w) {
    total_weights += uint64_t(wbytes(w));
  }
  // Count how many times each block executes per pass (handles looped architectures like Inkling cleanly).
  std::vector<int> block_visits(size_t(std::max(d.n_blocks, 0)), 0);
  const auto prog = model->prefill_program();
  if (!prog.empty()) {
    for (const flyx_node& n : prog) {
      if (n.kind == FLYX_NODE_RUN && n.block >= 0 && n.block < d.n_blocks) {
        ++block_visits[size_t(n.block)];
      }
    }
  } else {
    std::fill(block_visits.begin(), block_visits.end(), 1);
  }
  for (int32_t i = 0; i < d.n_blocks; ++i) {
    const int visits = block_visits[size_t(i)];
    if (visits <= 0) continue;
    const flyx_block& blk = d.blocks[i];
    double blk_dec = 0.0;
    double blk_flops = 0.0;
    switch (blk.kind) {
      case FLYX_BLOCK_ATTN: {
        const auto& a = blk.attn;
        blk_dec = wbytes(a.q) + wbytes(a.k) + wbytes(a.v) + wbytes(a.o);
        const double qd = double(a.n_heads) * double(a.head_dim);
        const double kvd = double(a.n_kv) * double(a.head_dim);
        blk_flops = 2.0 * double(a.hidden) * (qd + 2.0 * kvd + qd);
        break;
      }
      case FLYX_BLOCK_REL_ATTN: {
        const auto& a = blk.rel_attn;
        blk_dec = wbytes(a.q) + wbytes(a.k) + wbytes(a.v) + wbytes(a.o) + wbytes(a.rel);
        const double qd = double(a.n_heads) * double(a.head_dim);
        const double kvd = double(a.n_kv) * double(a.head_dim);
        blk_flops = 2.0 * double(a.hidden) * (2.0 * qd + 2.0 * kvd + double(a.n_heads) * double(a.d_rel));
        break;
      }
      case FLYX_BLOCK_GDN: {
        const auto& g = blk.gdn;
        blk_dec = wbytes(g.qkv) + wbytes(g.z) + wbytes(g.out);
        const double c = double(2 * g.nk * g.dk + g.nv * g.dv);
        blk_flops = 2.0 * double(g.hidden) * (c + 2.0 * double(g.nv * g.dv));
        break;
      }
      case FLYX_BLOCK_MLP: {
        const auto& m = blk.mlp;
        blk_dec = wbytes(m.gate) + wbytes(m.up) + wbytes(m.down);
        blk_flops = 6.0 * double(m.hidden) * double(m.inter);
        break;
      }
      case FLYX_BLOCK_MOE: {
        const auto& m = blk.moe;
        const double all_exp = (m.gate_up >= 0 ? wbytes(m.gate_up) : (wbytes(m.gate) + wbytes(m.up))) + wbytes(m.down);
        const double share = m.n_experts > 0 ? (double(std::max(m.top_k, 1)) / double(m.n_experts)) : 1.0;
        const double shared_w =
            m.shared_inter > 0 ? (wbytes(m.shared_gate) + wbytes(m.shared_up) + wbytes(m.shared_down)) : 0.0;
        blk_dec = all_exp * share + wbytes(m.router) + shared_w;
        blk_flops = 6.0 * double(m.hidden) * double(m.inter) * double(std::max(m.top_k, 1)) +
                    (m.shared_inter > 0 ? 6.0 * double(m.hidden) * double(m.shared_inter) : 0.0);
        break;
      }
      case FLYX_BLOCK_HEAD: {
        blk_dec = wbytes(blk.head.w);
        blk_flops = 2.0 * double(blk.head.hidden) * double(blk.head.vocab_out);
        break;
      }
      default:
        break;
    }
    dec_bytes += blk_dec * double(visits);
    flops_per_row += blk_flops * double(visits);
  }
  *out_active_decode_bytes = dec_bytes;
  *out_flops_per_row = flops_per_row;
  if (out_total_weight_bytes) *out_total_weight_bytes = total_weights;
}

}  // namespace

bool run_probe_lite(const ProbeLiteInputs& in, plan::HardwareSpeeds* out, std::string* err) {
  if (!out) {
    if (err) *err = "run_probe_lite: null output";
    return false;
  }
  *out = {};
  const double t_start = os::now_ms();
  out->vmm = in.vmm_cost;

  const bool is_cpu = !in.api || (in.api->name && std::string(in.api->name) == "cpu_ref");
  out->is_cpu_backend = is_cpu;

  if (is_cpu) {
    // Reference CPU backend: all objects live in host RAM; provide deterministic CPU baseline speeds so
    // UnifiedPlanner and PlanAllocator execute the identical code path on cpu_ref.
    out->pcie_h2d_bytes_per_ms = 50.0e6;
    out->pcie_d2h_bytes_per_ms = 50.0e6;
    out->stage_bytes_per_ms = 50.0e6;
    out->decode_copy_bytes_per_ms = 50.0e6;
    out->host_read_bytes_per_ms = 50.0e6;
    out->cpu_cold_bytes_per_ms = 25.0e6;
    out->gpu_hbm_bytes_per_ms = 50.0e6;
    out->gpu_compute_flops_per_ms = 1.0e8;
    out->gpu_attn_flops_per_ms = 1.0e8;
    out->gpu_launch_overhead_ms = 0.001;
    out->version = 1;
    return true;
  }

  // 1. Measure real PCIe pinned H2D & D2H rates (fast: single 32 MiB median probe).
  if (in.api->startup_measure_pcie) {
    constexpr uint64_t kPcieBytes = 32ull << 20;
    flyx_startup_point_result pm{};
    if (in.api->startup_measure_pcie(/*direction=h2d*/ 0, /*pinned=*/1, kPcieBytes, 3, &pm) == 0 && pm.ok &&
        pm.min_ms > 0.0) {
      out->pcie_h2d_bytes_per_ms = double(kPcieBytes) / (0.5 * (pm.min_ms + pm.max_ms));
    }
    pm = {};
    if (in.api->startup_measure_pcie(/*direction=d2h*/ 1, /*pinned=*/1, kPcieBytes, 3, &pm) == 0 && pm.ok &&
        pm.min_ms > 0.0) {
      out->pcie_d2h_bytes_per_ms = double(kPcieBytes) / (0.5 * (pm.min_ms + pm.max_ms));
    }
  }
  if (!(out->pcie_h2d_bytes_per_ms > 0.0) && in.api->link_rate) {
    double lr = 0.0;
    if (in.api->link_rate(&lr) == 0 && lr > 0.0) out->pcie_h2d_bytes_per_ms = lr;
  }
  if (!(out->pcie_h2d_bytes_per_ms > 0.0)) out->pcie_h2d_bytes_per_ms = 24.0e6;  // conservative Gen4 x16 floor
  if (!(out->pcie_d2h_bytes_per_ms > 0.0)) out->pcie_d2h_bytes_per_ms = out->pcie_h2d_bytes_per_ms * 0.9;

  // 2. Measure real CPU pageable->pinned staging (1 thread) and multi-thread copy-back rates (~25 ms).
  //    During 3-timeline pipelined execution, 1-thread staging (read pageable + write pinned = 2 DRAM streams)
  //    runs concurrently with PCIe H2D DMA (read pinned = 1 DRAM stream), scaling sustainable staging rate by 2/3.
  const unsigned hw = std::thread::hardware_concurrency();
  const size_t mt_threads = std::clamp<size_t>(hw / 4u, size_t(2), size_t(4));
  const double solo_stage = measure_cpu_stage_rate(in.api, 1);
  out->stage_bytes_per_ms = solo_stage * (2.0 / 3.0);
  out->decode_copy_bytes_per_ms = measure_cpu_stage_rate(in.api, mt_threads);
  if (!(out->stage_bytes_per_ms > 0.0)) out->stage_bytes_per_ms = out->pcie_h2d_bytes_per_ms * 0.5;
  if (!(out->decode_copy_bytes_per_ms > 0.0)) out->decode_copy_bytes_per_ms = out->stage_bytes_per_ms;

  // 3. Read backend's already-measured host_read & CPU cold-expert rates from plan_facts (0 extra ms).
  //    Note: flyx_plan_facts::{link, cpu_dot} are reported in bytes/second (convert to bytes/ms).
  if (in.api->plan_facts && in.bmodel) {
    flyx_plan_facts pf{};
    if (in.api->plan_facts(in.bmodel, &pf) == 0) {
      if (pf.link > 0.0) out->host_read_bytes_per_ms = pf.link / 1000.0;
      const double cpu_dot = std::max({pf.cpu_dot[0], pf.cpu_dot[1], pf.hybrid_dot[0], pf.hybrid_dot[1]});
      if (cpu_dot > 0.0) out->cpu_cold_bytes_per_ms = cpu_dot / 1000.0;
      if (pf.link > 0.0 && !(out->pcie_h2d_bytes_per_ms > 0.0)) out->pcie_h2d_bytes_per_ms = pf.link / 1000.0;
    }
  }
  if (!(out->host_read_bytes_per_ms > 0.0)) out->host_read_bytes_per_ms = out->pcie_h2d_bytes_per_ms;
  if (!(out->cpu_cold_bytes_per_ms > 0.0)) out->cpu_cold_bytes_per_ms = out->decode_copy_bytes_per_ms * 0.65;

  // 4. Derive real effective GPU HBM bandwidth and compute FLOP/s from measured device calibration + model geometry.
  double active_dec_bytes = 0.0, flops_per_row = 0.0;
  uint64_t total_weight_bytes = 0;
  model_weight_and_flop_summary(in.model, &active_dec_bytes, &flops_per_row, &total_weight_bytes);

  flyx_device_info dev{};
  const bool have_dev = (in.api->probe && in.api->probe(&dev) == 0 && dev.mem_total > 0);
  // Only derive GPU HBM bandwidth from plain_round_ms when the model comfortably fits in VRAM (so plain_round_ms is
  // not dominated by PCIe host_read latency for cold off-GPU experts).
  const bool likely_all_resident =
      have_dev && total_weight_bytes > 0 && double(total_weight_bytes) <= double(dev.mem_total) * 0.80;
  if (likely_all_resident && in.plain_round_ms > 0.5 && active_dec_bytes > 0.0) {
    out->gpu_hbm_bytes_per_ms = std::clamp(active_dec_bytes / in.plain_round_ms, 50.0e6, 3.5e9);
  }
  if (!(out->gpu_hbm_bytes_per_ms > 0.0)) {
    if (have_dev) {
      // Conservative measured-free starting point refined immediately after the first real pass via ingest_async.
      out->gpu_hbm_bytes_per_ms = 600.0e6;
    } else {
      out->gpu_hbm_bytes_per_ms = 400.0e6;
    }
  }

  if (in.measured_prefill_rows > 0 && in.measured_prefill_ms > 0.5 && flops_per_row > 0.0) {
    const double total_flops = flops_per_row * double(in.measured_prefill_rows);
    out->gpu_compute_flops_per_ms = std::clamp(total_flops / in.measured_prefill_ms, 1.0e9, 2.0e12);
    out->gemm_anchors.push_back({in.measured_prefill_rows, out->gpu_compute_flops_per_ms});
  } else {
    // Anchor compute FLOP/ms from measured HBM bandwidth using typical modern GPU arithmetic intensity (~180-220 FLOP/B)
    // and refine online on the very first real prefill pass via ExecutionMetrics!
    out->gpu_compute_flops_per_ms = out->gpu_hbm_bytes_per_ms * 200.0;
    out->gemm_anchors = {
        {1, out->gpu_compute_flops_per_ms * 0.08},
        {16, out->gpu_compute_flops_per_ms * 0.30},
        {512, out->gpu_compute_flops_per_ms * 0.85},
        {4096, out->gpu_compute_flops_per_ms},
    };
  }
  out->gpu_attn_flops_per_ms = out->gpu_compute_flops_per_ms * 0.75;
  out->version = 1;
  out->version_anchor_h2d = out->pcie_h2d_bytes_per_ms;
  out->version_anchor_d2h = out->pcie_d2h_bytes_per_ms;
  out->version_anchor_stage = out->stage_bytes_per_ms;
  out->version_anchor_hbm = out->gpu_hbm_bytes_per_ms;
  out->version_anchor_compute = out->gpu_compute_flops_per_ms;

  const double elapsed_ms = os::now_ms() - t_start;
  log::info("flyx: probe-lite %.1f ms (PCIe H2D %.1f / D2H %.1f GB/s, stage %.1f / mt %.1f GB/s, "
            "host_read %.1f / cpu_cold %.1f GB/s, HBM %.0f GB/s, compute %.1f TFLOP/s)",
            elapsed_ms, out->pcie_h2d_bytes_per_ms / 1e6, out->pcie_d2h_bytes_per_ms / 1e6,
            out->stage_bytes_per_ms / 1e6, out->decode_copy_bytes_per_ms / 1e6,
            out->host_read_bytes_per_ms / 1e6, out->cpu_cold_bytes_per_ms / 1e6,
            out->gpu_hbm_bytes_per_ms / 1e6, out->gpu_compute_flops_per_ms / 1e9);
  return true;
}

}  // namespace flyx::exec
