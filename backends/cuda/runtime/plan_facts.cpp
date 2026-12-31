// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The plan chooser's figures (flyx_plan_facts): which cold-expert arithmetic the loaded model runs, the machine's rates
// for every candidate choice (one expert_path probe, cached per machine) and the shared DDR envelope where the load
// probed it.  It reads; nothing here changes what runs.
#include <algorithm>
#include <cstdio>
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
void scan_moe_dtypes(const MoeBlock& moe, bool* has_q4k, bool* has_nvfp4, bool* has_bf16) {
  for (const ExpertMatFormat& w : expert_formats(moe)) {
    if (w.planes.blk_data) *has_q4k |= w.mat.blk.q8 && w.mat.blk.dtype == FLYX_DT_GGML_Q4_K;
    else if (w.planes.q) *has_nvfp4 = true;
    else if (w.planes.w) *has_bf16 = true;
  }
}

// What the CPU and the GPU read of the host's memory at the same time, measured once a model (cached per machine),
// into `out`: the CPU's work on weights runs beside the ring's copies, whichever kernel does it.  Under plan_rates_mu.
void report_shared_ddr(flyx_bmodel* m, flyx_plan_facts* out) {
  if (m->ddr.points.empty()) {
    m->ddr = machine_ddr_envelope(m->opt, m->verbose);
    const int beside = threads_beside_gpu_reads(m->ddr);
    if (m->verbose && beside > 0)
      std::fprintf(stderr, "flyx-cuda: staging copies beside the GPU's DMA take up to %d threads (DDR envelope)\n",
                   beside);
  }
  out->n_ddr = int32_t(std::min<size_t>(m->ddr.points.size(), FLYX_MAX_DDR_POINTS));
  for (int i = 0; i < out->n_ddr; ++i) {
    const DdrPoint& at = m->ddr.points[size_t(i)];
    out->ddr[i].cpu_threads = at.cpu_threads;
    out->ddr[i].gpu_read = at.gpu_read;
    out->ddr[i].cpu_read = at.cpu_read;
  }
}
}  // namespace

int plan_facts(flyx_bmodel* m, flyx_plan_facts* out) {
  if (!m || !out) return -1;
  if (device_lost()) return fail_device_lost();
  *out = {};
  const bool has_paged_moe =
      std::any_of(m->blocks.begin(), m->blocks.end(), [](const Block& b) { return std::holds_alternative<MoeBlock>(b); });
  // The target's dense layers: no drafter's MLP, nor one an MoE block runs beside its experts.
  std::vector<char> beside(m->blocks.size(), 0);
  for (const Block& b : m->blocks)
    if (const auto* moe = std::get_if<MoeBlock>(&b); moe && moe->mlp >= 0) beside[size_t(moe->mlp)] = 1;
  const bool exact_situ = m->opt.kernels.moe_situ == kSituExact;
  bool has_dense_q4k = false;
  for (size_t bi = 0; bi < m->blocks.size(); ++bi) {
    if (beside[bi] || m->of_drafter(bi)) continue;
    const auto* mlp = std::get_if<MlpBlock>(&m->blocks[bi]);
    if (!mlp) continue;
    if (paged::dense_mlp_cpu_fit(*mlp)) has_dense_q4k = true;
  }
  try {
    // The dense layers' in-place read, whatever the model's experts: a layout may leave any dense layer in host memory.
    out->host_read_measured = dense_read_rate(m->blocks, m->opt) * 1e9;
  } catch (const CudaContextFatal& e) {
    return fail_exception(e, "plan_facts: ");
  } catch (const std::exception&) {
    out->host_read_measured = 0;  // no rate: the generic mapped read prices the dense layers
  }
  try {
    // A prompt pass's experts read in place where its layer does not copy them: measured only where one
    // layer's passes do not.
    out->pass_read_measured = expert_pass_read_rate(m) * 1e9;
  } catch (const CudaContextFatal& e) {
    return fail_exception(e, "plan_facts: ");
  } catch (const std::exception&) {
    out->pass_read_measured = 0;  // no rate: such reads are priced as copies
  }
  if (!has_paged_moe && !has_dense_q4k) return 0;  // nothing offloaded to CPU: no choice to report
  try {
    out->exact_situ = exact_situ;
    if (!has_paged_moe) {
      // Pure dense Q4_K model: the dense MLP kernel's rates by round width, its one-row DRAM BW and its compute ceiling
      // (cached_dense_cpu_mlp_rates: no MoE NVFP4 probes needed; < 1 ms on cached loads), and the shared DDR envelope,
      // which bounds them beside the streamed layers' copies.
      out->rounds = kNvfp4RoundsQ8;
      out->cpu_gpu_order = exact_situ;
      Q4KPanelRates qr{};
      const int eff_threads = dense_cpu_mlp_threads(m->opt);
      {
        std::lock_guard<std::mutex> lock(m->plan_rates_mu);
        if (!m->plan_q4k_rates_ready) {
          m->plan_q4k_rates = cached_dense_cpu_mlp_rates(m->opt);
          m->plan_q4k_rates_ready = true;
        }
        qr = m->plan_q4k_rates;
        report_shared_ddr(m, out);
        out->cold_worker_threads = eff_threads;
      }
      out->hybrid_dot[kNvfp4RoundsQ8] = qr.bw_gbs * 1e9;
      out->cpu_cold_flops[kNvfp4RoundsQ8] = qr.gflops * 1e9;
      static_assert(Q4KPanelRates::kWidths == FLYX_DENSE_CPU_WIDTHS);
      for (int k = 0; k < FLYX_DENSE_CPU_WIDTHS; ++k) {
        out->dense_cpu_rows[k] = qr.widths[k];
        out->dense_cpu_read[k] = qr.width_read_gbs[k] * 1e9;
      }
      out->dense_cpu_repack = qr.repack_gbs * 1e9;
      out->hybrid_threads = eff_threads;
      return 0;
    }
    out->rounds = m->opt.kernels.moe_nvfp4_rounds;
    // Split-plane CPU cold kernels (cold_q8.cpp for NVFP4/Q8_0, q4k_panel.cpp panel_cu32 for Q4_K) reproduce GPU
    // k_moe_blocks_q8_dp4a bit-for-bit (0 ULP, 32-stream warp xor-tree). Report cpu_gpu_order=true only when every
    // target MoE block in the model uses one of those bit-exact dtypes with exact SiTU/SwiGLU and no biases
    // (draft-only MTP MoE blocks stay resident as drafter_weights and never run on the cold CPU path, matching
    // nvfp4_expert_file). The per-block rule is cold_layer_caps' CPU_EXACT bit's (ABI 112), so global and per-layer
    // evidence agree.
    bool all_moe_bit_exact = out->exact_situ;
    bool any_moe = false;
    bool has_q4k_moe = false;
    bool has_nvfp4_moe = false;
    bool has_bf16_moe = false;
    bool cache_mxfp4 = paged::cache_split_auto(m);
    int latent = 0, inter = 0;
    int expert_k = 0;  // the first target MoE block's hidden size: the K of its cold experts' gate|up dots
    for (size_t bi = 0; bi < m->blocks.size(); ++bi) {
      if (beside[bi] || m->of_drafter(bi) || !std::holds_alternative<MoeBlock>(m->blocks[bi])) continue;
      const auto& moe = std::get<MoeBlock>(m->blocks[bi]);
      if (!any_moe) {
        latent = moe.latent;
        inter = moe.inter;
      }
      // The hardware registry has a single pair of active CPU rates. A mixed target
      // must not price its cache with another layer's arithmetic or dimensions.
      cache_mxfp4 = cache_mxfp4 && moe.latent == latent && moe.inter == inter && paged::cache_split_shape(moe);
      if (!any_moe) expert_k = moe.hidden;
      any_moe = true;
      scan_moe_dtypes(moe, &has_q4k_moe, &has_nvfp4_moe, &has_bf16_moe);
      if (all_moe_bit_exact && !paged::moe_cold_cpu_bit_exact(moe, out->rounds)) {
        all_moe_bit_exact = false;
      }
    }
    out->cpu_gpu_order = any_moe && all_moe_bit_exact;
    cache_mxfp4 = cache_mxfp4 && any_moe;
    if (cache_mxfp4) {
      // Squared ReLU always uses the shared exact sequence regardless of moe_situ.
      out->exact_situ = out->cpu_gpu_order = 1;
      out->rounds = kNvfp4RoundsQ8;
      expert_k = latent;
    }
    PathRates r{};
    {
      std::lock_guard<std::mutex> lock(m->plan_rates_mu);
      if (!m->plan_rates_ready) {
        m->plan_rates = expert_path_rates(m->opt, nullptr, expert_k, cache_mxfp4 ? inter : 0);
        m->plan_rates_ready = true;
      }
      report_shared_ddr(m, out);
      r = m->plan_rates;
      out->cold_worker_threads = effective_hybrid_threads(m->opt);
    }
    out->link = r.link * 1e9;
    out->link_mapped = r.link_mapped * 1e9;
    out->cpu_dot[0] = r.cpu_ggml * 1e9;
    out->hybrid_dot[kNvfp4RoundsQ8] = r.exact_q8 * 1e9;
    out->cpu_cold_flops[kNvfp4RoundsQ8] = r.exact_q8_gflops * 1e9;
    // Calibrate Q4_K 16-row panel CUDA-exact throughput (panel_cu32) when target MoE blocks use Q4_K so the planner
    // sees the true ~45-51 GB/s panel streaming rate and multi-row GFLOP/s instead of the NVFP4 probe or zero.
    if (has_q4k_moe && out->rounds >= 0 && out->rounds < 3 &&
        (!has_nvfp4_moe || out->rounds == kNvfp4RoundsMma)) {
      const Q4KPanelRates qr = cached_q4k_panel_rates(m->opt);
      if (qr.bw_gbs > 0.0) out->hybrid_dot[out->rounds] = qr.bw_gbs * 1e9;
      if (qr.gflops > 0.0) out->cpu_cold_flops[out->rounds] = qr.gflops * 1e9;
    }
    // The same for experts held as bf16 rows (cold_bf16.cpp's kernel), beside NVFP4 ones only in rounds that leave
    // those to the GPU; Q4_K ones beside them are priced for both.
    if (has_bf16_moe && !has_q4k_moe && out->rounds >= 0 && out->rounds < 3 &&
        (!has_nvfp4_moe || out->rounds == kNvfp4RoundsMma)) {
      const Q4KPanelRates br = cached_cold_bf16_rates(m->opt);
      if (br.bw_gbs > 0.0) out->hybrid_dot[out->rounds] = br.bw_gbs * 1e9;
      if (br.gflops > 0.0) out->cpu_cold_flops[out->rounds] = br.gflops * 1e9;
    }
    double pg_r1_ovh = 0.0, pg_r1_save = 0.0, pg_m_ovh = 0.0, pg_m_save = 0.0;
    if (paged::read_paged_gather_probe(m, &pg_r1_ovh, &pg_r1_save, &pg_m_ovh, &pg_m_save)) {
      if (pg_r1_ovh > 0.0) out->gather_overhead_ms = pg_r1_ovh;
      out->gather_save_per_cold_ms = pg_r1_save;
    }
    out->cpu_threads = r.cpu_threads;
    out->hybrid_threads = r.hybrid_threads;
    return 0;
  } catch (const std::exception& e) {
    return fail_exception(e, "plan_facts: ");
  }
}

}  // namespace flyx::cuda
