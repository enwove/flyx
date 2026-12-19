// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The plan chooser's figures (flyx_plan_facts, ABI 67): the loaded cold-expert choice, the machine's rates for every
// candidate choice (one expert_path probe, cached per machine), the shared DDR envelope where the load probed it, and
// the loaded path's decode counters.  It reads; nothing here changes what runs.
#include <algorithm>
#include <cstring>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>

#include "backends/cuda/backend.h"
#include "backends/cuda/loader/paged_group_layout.h"
#include "backends/cuda/runtime/offload/ddr_envelope.h"
#include "backends/cuda/runtime/offload/dense_read.h"
#include "backends/cuda/runtime/offload/expert_path.h"
#include "backends/cuda/runtime/offload/hybrid_pool.h"
#include "backends/cuda/runtime/offload/q4k_panel.h"
#include "backends/cuda/runtime/paged/bind_weights.h"

namespace flyx::cuda {
namespace {
// The hybrid's mode now for rounds of `rows` (the online take may choose it per row class: HybridPool::down_mode).
int hybrid_mode_of(const HybridPool* pool, int rows) { return pool ? (pool->down_mode(rows) ? 2 : 1) : 0; }

Q4KPanelRates cached_q4k_panel_rates(int threads, CpuIsa isa) {
  static std::mutex mu;
  static std::map<std::pair<int, int>, Q4KPanelRates> cache;
  const std::pair<int, int> key{threads, int(isa)};
  {
    std::lock_guard<std::mutex> lock(mu);
    if (const auto it = cache.find(key); it != cache.end()) return it->second;
  }
  const Q4KPanelRates measured = measure_q4k_panel_rates(threads, isa);
  std::lock_guard<std::mutex> lock(mu);
  return cache.emplace(key, measured).first->second;
}

void scan_moe_dtypes(const MoeBlock& moe, bool* has_q4k, bool* has_nvfp4) {
  auto check_mat = [&](const ExpertMat& mat, ExpertMatPlanes planes) {
    if (planes.blk_data) {
      if (mat.blk.q8 && mat.blk.dtype == FLYX_DT_GGML_Q4_K) *has_q4k = true;
    } else if (planes.q && planes.s) {
      *has_nvfp4 = true;
    }
  };
  if (moe.described_experts) {
    const PagedExpertLayer& dl = *moe.described_experts;
    auto check_p = [&](const PagedExpertProjection& p) {
      check_mat(expert_mat_at(p.layout, p.dtype, p.activations, 1, p.rows), expert_mat_planes(p.layout));
    };
    check_p(dl.gate_up);
    check_p(dl.down);
    if (moe.separate_gate_up && dl.separate) check_p(dl.up);
    return;
  }
  check_mat(moe.gate_up, ExpertMatPlanes::of(moe.gate_up));
  check_mat(moe.down, ExpertMatPlanes::of(moe.down));
  if (moe.separate_gate_up) check_mat(moe.up, ExpertMatPlanes::of(moe.up));
}
}  // namespace

int plan_facts(flyx_bmodel* m, flyx_plan_facts* out) {
  if (!m || !out) return -1;
  if (device_lost()) return fail_device_lost();
  *out = {};
  out->graph_captures = m->graph_captures.load(std::memory_order_relaxed);
  out->capture_seconds = double(m->graph_capture_ns.load(std::memory_order_relaxed)) * 1e-9;
  const bool has_paged_moe =
      std::any_of(m->blocks.begin(), m->blocks.end(), [](const Block& b) { return std::holds_alternative<MoeBlock>(b); });
  try {
    // The dense layers' in-place read, whatever the model's experts: a layout may leave any dense layer in host memory.
    out->host_read_measured = dense_read_rate(m->blocks, m->opt) * 1e9;
  } catch (const CudaContextFatal& e) {
    return fail_exception(e, "plan_facts: ");
  } catch (const std::exception&) {
    out->host_read_measured = 0;  // no rate: the generic mapped read prices the dense layers
  }
  if (!has_paged_moe) return 0;  // nothing offloaded: no choice to report
  try {
    out->rounds = nvfp4_rounds_of(m->opt.kernels);
    out->exact_situ = m->opt.kernels.moe_situ == kSituExact;
    // Split-plane CPU cold kernels (cold_q8.cpp for NVFP4/Q8_0, q4k_panel.cpp panel_cu32 for Q4_K) reproduce GPU
    // k_moe_blocks_q8_dp4a bit-for-bit (0 ULP, 32-stream warp xor-tree). Report cpu_gpu_order=true only when every
    // target MoE block in the model uses one of those bit-exact dtypes with exact SiTU/SwiGLU and no biases
    // (draft-only MTP MoE blocks stay resident as drafter_weights and never run on the cold CPU path, matching
    // nvfp4_expert_file). The per-block rule is cold_layer_caps' CPU_EXACT bit's (ABI 112), so global and per-layer
    // evidence agree.
    std::vector<uint8_t> draft_moe(m->blocks.size(), 0);
    for (const auto& b : m->blocks) {
      if (const auto* mtp = std::get_if<MtpBlock>(&b);
          mtp && mtp->mlp >= 0 && size_t(mtp->mlp) < m->blocks.size() &&
          std::holds_alternative<MoeBlock>(m->blocks[size_t(mtp->mlp)])) {
        draft_moe[size_t(mtp->mlp)] = 1;
      }
    }
    bool all_moe_bit_exact = out->exact_situ;
    bool any_moe = false;
    bool has_q4k_moe = false;
    bool has_nvfp4_moe = false;
    for (size_t bi = 0; bi < m->blocks.size(); ++bi) {
      if (draft_moe[bi] || !std::holds_alternative<MoeBlock>(m->blocks[bi])) continue;
      const auto& moe = std::get<MoeBlock>(m->blocks[bi]);
      any_moe = true;
      scan_moe_dtypes(moe, &has_q4k_moe, &has_nvfp4_moe);
      if (all_moe_bit_exact && !paged::moe_cold_cpu_bit_exact(moe, out->rounds)) {
        all_moe_bit_exact = false;
      }
    }
    out->cpu_gpu_order = any_moe && all_moe_bit_exact;
    PathRates r{};
    uint64_t machine = 0;
    {
      std::lock_guard<std::mutex> lock(m->plan_rates_mu);
      if (!m->plan_rates_ready) {
        m->plan_rates = expert_path_rates(m->opt);
        m->plan_machine = expert_path_machine_key(m->opt);
        m->plan_rates_ready = true;
      }
      if (has_paged_moe && m->ddr.points.empty()) {
        m->ddr = machine_ddr_envelope(m->opt, m->verbose);
      }
      r = m->plan_rates;
      machine = m->plan_machine;
      out->cold_worker_threads = effective_hybrid_threads(m->opt);
    }
    out->machine = machine;
    out->link = r.link * 1e9;
    out->link_mapped = r.link_mapped * 1e9;
    out->cpu_dot[0] = r.cpu_ggml * 1e9;
    out->cpu_dot[1] = r.cpu_gpu * 1e9;
    out->hybrid_dot[kNvfp4RoundsVec] = r.exact_vec * 1e9;
    out->hybrid_dot[kNvfp4RoundsQ8] = r.exact_q8 * 1e9;
    out->cpu_cold_flops[kNvfp4RoundsVec] = r.exact_vec_gflops * 1e9;
    out->cpu_cold_flops[kNvfp4RoundsQ8] = r.exact_q8_gflops * 1e9;
    // Calibrate Q4_K 16-row panel CUDA-exact throughput (panel_cu32) when target MoE blocks use Q4_K so the planner
    // sees the true ~45-51 GB/s panel streaming rate and multi-row GFLOP/s instead of the NVFP4 probe or zero.
    if (has_q4k_moe && !expert_path_rates_overridden() && out->rounds >= 0 && out->rounds < 3 &&
        (!has_nvfp4_moe || out->rounds == kNvfp4RoundsMma)) {
      const CpuIsa widest = cold_fast_isa();
      const CpuIsa q4k_isa = m->opt.expert_simd >= 512 ? widest
                             : m->opt.expert_simd >= 256 ? std::min(widest, CpuIsa::avx2)
                                                         : CpuIsa::scalar;
      const Q4KPanelRates qr = cached_q4k_panel_rates(out->cold_worker_threads, q4k_isa);
      if (qr.bw_gbs > 0.0) out->hybrid_dot[out->rounds] = qr.bw_gbs * 1e9;
      if (qr.gflops > 0.0) out->cpu_cold_flops[out->rounds] = qr.gflops * 1e9;
    }
    double pg_r1_ovh = 0.0, pg_r1_save = 0.0, pg_m_ovh = 0.0, pg_m_save = 0.0;
    if (paged::read_paged_gather_probe(m, &pg_r1_ovh, &pg_r1_save, &pg_m_ovh, &pg_m_save)) {
      if (pg_r1_ovh > 0.0) out->gather_overhead_ms = pg_r1_ovh;
      out->gather_save_per_cold_ms = pg_r1_save;
    }
    out->cpu_threads = r.cpu_threads;
    out->hybrid_threads = r.hybrid_threads;
    out->n_ddr = int32_t(std::min<size_t>(m->ddr.points.size(), FLYX_MAX_DDR_POINTS));
    for (int i = 0; i < out->n_ddr; ++i) {
      out->ddr[i].cpu_threads = m->ddr.points[size_t(i)].cpu_threads;
      out->ddr[i].gpu_read = m->ddr.points[size_t(i)].gpu_read;
      out->ddr[i].cpu_read = m->ddr.points[size_t(i)].cpu_read;
    }
    return 0;
  } catch (const std::exception& e) {
    return fail_exception(e, "plan_facts: ");
  }
}

}  // namespace flyx::cuda
