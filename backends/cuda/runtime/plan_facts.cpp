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
#include "backends/cuda/runtime/offload/ddr_envelope.h"
#include "backends/cuda/runtime/offload/dense_read.h"
#include "backends/cuda/runtime/offload/expert_path.h"
#include "backends/cuda/runtime/offload/hybrid_pool.h"
#include "backends/cuda/runtime/offload/q4k_panel.h"
#include "backends/cuda/runtime/paged/bind_weights.h"

namespace flyx::cuda {
namespace {
// The rates of the CPU pool's kernels over the experts the rounds may give it (`values` of each type), as one: every
// type's by the share of the experts it holds.  A type with no rate is priced as the others.
Q4KPanelRates cold_cpu_rates(const BackendOptions& o, const std::map<int, double>& values) {
  double bytes = 0, flops = 0, read_ns = 0, dot_ns = 0;
  for (const auto& [dtype, n] : values) {
    const Q4KPanelRates r = cached_cold_rates(o, dtype);
    if (!(r.bw_gbs > 0) || !(r.gflops > 0)) continue;
    const int block = cold_split_block_align(dtype);
    const double read = n * double(cold_row_payload_bytes(dtype, block) + cold_row_scale_bytes(dtype, block)) / block;
    bytes += read, read_ns += read / r.bw_gbs;
    flops += 2 * n, dot_ns += 2 * n / r.gflops;
  }
  Q4KPanelRates all{};
  if (bytes > 0) all.bw_gbs = bytes / read_ns, all.gflops = flops / dot_ns;
  return all;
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
      {
        std::lock_guard<std::mutex> lock(m->plan_rates_mu);
        if (!m->plan_rates_ready) {
          m->plan_cpu_rates = cached_dense_cpu_mlp_rates(m->opt);
          m->plan_rates_ready = true;
        }
        qr = m->plan_cpu_rates;
        report_shared_ddr(m, out);
      }
      out->cold_worker_threads = dense_cpu_mlp_threads(m->opt);
      out->cpu_cold_read = qr.bw_gbs * 1e9;
      out->cpu_cold_flops = qr.gflops * 1e9;
      static_assert(Q4KPanelRates::kWidths == FLYX_DENSE_CPU_WIDTHS);
      for (int k = 0; k < FLYX_DENSE_CPU_WIDTHS; ++k) {
        out->dense_cpu_rows[k] = qr.widths[k];
        out->dense_cpu_read[k] = qr.width_read_gbs[k] * 1e9;
      }
      out->dense_cpu_repack = qr.repack_gbs * 1e9;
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
    bool cache_mxfp4 = paged::cache_split_auto(m);
    std::map<int, double> cold_values;  // the target's experts, by the type the CPU takes them in
    for (size_t bi = 0; bi < m->blocks.size(); ++bi) {
      if (beside[bi] || m->of_drafter(bi) || !std::holds_alternative<MoeBlock>(m->blocks[bi])) continue;
      const auto& moe = std::get<MoeBlock>(m->blocks[bi]);
      cache_mxfp4 = cache_mxfp4 && paged::cache_split_shape(moe);
      any_moe = true;
      paged::add_cold_cpu_values(moe, out->rounds, &cold_values);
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
    }
    {
      std::lock_guard<std::mutex> lock(m->plan_rates_mu);
      if (!m->plan_rates_ready) {
        m->plan_link_rates = expert_path_rates(m->opt);
        m->plan_cpu_rates = cold_cpu_rates(m->opt, cold_values);
        m->plan_rates_ready = true;
      }
      report_shared_ddr(m, out);
      out->link = m->plan_link_rates.link * 1e9;
      out->link_mapped = m->ddr.best_mapped_read(m->plan_link_rates.link_mapped * 1e9);
      out->cpu_cold_read = m->plan_cpu_rates.bw_gbs * 1e9;
      out->cpu_cold_flops = m->plan_cpu_rates.gflops * 1e9;
    }
    out->cold_worker_threads = effective_hybrid_threads(m->opt);
    double pg_r1_ovh = 0.0, pg_r1_save = 0.0, pg_m_ovh = 0.0, pg_m_save = 0.0;
    if (paged::read_paged_gather_probe(m, &pg_r1_ovh, &pg_r1_save, &pg_m_ovh, &pg_m_save)) {
      if (pg_r1_ovh > 0.0) out->gather_overhead_ms = pg_r1_ovh;
      out->gather_save_per_cold_ms = pg_r1_save;
    }
    return 0;
  } catch (const std::exception& e) {
    return fail_exception(e, "plan_facts: ");
  }
}

}  // namespace flyx::cuda
