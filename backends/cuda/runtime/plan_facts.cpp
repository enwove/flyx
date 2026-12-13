// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The plan chooser's figures (flyx_plan_facts, ABI 67): the loaded cold-expert choice, the machine's rates for every
// candidate choice (one expert_path probe, cached per machine), the shared DDR envelope where the load probed it, and
// the loaded path's decode counters.  It reads; nothing here changes what runs.
#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <string>

#include "backends/cuda/backend.h"
#include "backends/cuda/runtime/offload/ddr_envelope.h"
#include "backends/cuda/runtime/offload/expert_path.h"
#include "backends/cuda/runtime/offload/hybrid_pool.h"
#include "backends/cuda/runtime/offload/mapped_experts.h"
#include "backends/cuda/runtime/offload/offload_runtime.h"
#include "backends/cuda/runtime/paged/bind_weights.h"

namespace flyx::cuda {
namespace {
// The hybrid's mode now for rounds of `rows` (the online take may choose it per row class: HybridPool::down_mode).
int hybrid_mode_of(const HybridPool* pool, int rows) { return pool ? (pool->down_mode(rows) ? 2 : 1) : 0; }
}  // namespace

int plan_facts(flyx_bmodel* m, flyx_plan_facts* out) {
  if (!m || !out) return -1;
  if (device_lost()) return fail_device_lost();
  *out = {};
  out->graph_captures = m->graph_captures.load(std::memory_order_relaxed);
  out->capture_seconds = double(m->graph_capture_ns.load(std::memory_order_relaxed)) * 1e-9;
  OffloadRuntime* o = m->offload.get();
  const bool legacy_offload = o && (o->maps_experts() || o->experts());
  bool has_paged_moe = false;
  if (m->paged || m->skeleton_mode) {
    for (const auto& b : m->blocks) {
      if (std::holds_alternative<MoeBlock>(b)) {
        has_paged_moe = true;
        break;
      }
    }
  }
  if (!legacy_offload && !has_paged_moe) return 0;  // nothing offloaded: no choice to report
  try {
    if (legacy_offload) {
      out->path = o->maps_experts() ? (o->hybrid() ? 2 : 1) : 3;
      out->hybrid_mode = out->path == 2 ? hybrid_mode_of(o->hybrid(), 1) : 0;
      out->hybrid_mode_wide = out->path == 2 ? hybrid_mode_of(o->hybrid(), kHybridTakeWideRows) : 0;
      out->choice = 1;
    }
    out->cold_worker_threads = m->opt.expert_hybrid_threads > 0 ? m->opt.expert_hybrid_threads : hybrid_pool_threads(m->opt);
    out->rounds = nvfp4_rounds_of(m->opt.kernels);
    out->exact_situ = m->opt.kernels.moe_situ == kSituExact;
    // Split-plane CPU cold kernels (cold_q8.cpp) reproduce GPU k_moe_blocks_q8_dp4a bit-for-bit (0 ULP, 32-stream
    // warp xor-tree) for NVFP4 (under kNvfp4RoundsQ8) and Q8_0 (q8) experts. Report cpu_gpu_order=true only when
    // every target MoE block in the model uses one of those bit-exact dtypes with exact SiTU/SwiGLU and no biases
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
    bool all_moe_bit_exact = false;
    bool any_moe = false;
    if (out->exact_situ) {
      all_moe_bit_exact = true;
      for (size_t bi = 0; bi < m->blocks.size(); ++bi) {
        if (draft_moe[bi] || !std::holds_alternative<MoeBlock>(m->blocks[bi])) continue;
        any_moe = true;
        if (!paged::moe_cold_cpu_bit_exact(std::get<MoeBlock>(m->blocks[bi]), out->rounds)) {
          all_moe_bit_exact = false;
          break;
        }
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
    if (legacy_offload && o->maps_experts()) {
      const double rmb = o->mapped_experts().measured_read_ms_per_byte();
      if (rmb > 0.0) out->host_read_measured = 1000.0 / rmb;
      out->gather_overhead_ms = o->mapped_experts().r1_gather_overhead();
      out->gather_save_per_cold_ms = o->mapped_experts().r1_gather_save_per_cold();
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
    if (legacy_offload) {
      uint64_t pairs = 0, cold = 0, bytes = 0, cpu_path_cold = 0;
      double seconds = 0, resident = 0;
      o->decode_counts(&pairs, &cold, &bytes, &seconds, &resident, &cpu_path_cold);
      out->decode_cold_cpu_path = cpu_path_cold;
      out->decode_pairs = pairs;
      out->decode_cold = cold;
      out->cpu_cold_bytes = bytes;
      out->cpu_cold_seconds = seconds;
      out->resident = resident;
      o->switch_counts(&out->pool_start_seconds, &out->exchange_seconds, &out->exchanges, &out->redistribute_seconds,
                       &out->redistributed_pages);
    }
    return 0;
  } catch (const std::exception& e) {
    return fail_exception(e, "plan_facts: ");
  }
}

int plan_apply(flyx_bmodel* m, const flyx_cold_plan* plan, flyx_cold_state* out) {
  if (!m || !out) return -1;
  if (device_lost()) return fail_device_lost();
  *out = {};
  out->hybrid_cap = out->hybrid_ceiling = -1;
  const OffloadRuntime* o = m->offload.get();
  HybridPool* pool = m->cpu_workers();
  try {
    if (plan) {
      if (plan->hybrid_mode < -1) return fail("plan_apply: hybrid_mode must be -1 (keep), 0, 1, or 2");
      if (plan->hybrid_mode > 0) {
        if (plan->hybrid_mode != 1 && plan->hybrid_mode != 2)
          return fail("plan_apply: hybrid_mode must be 0, 1, or 2");
        if (!pool || !(pool->modes() & (1 << plan->hybrid_mode)))
          return fail("plan_apply: this load does not hand visits in that hybrid mode (another needs another load)");
      }
      const bool needs_tuned = plan->hybrid_restart || plan->hybrid_start >= 0;
      if (!pool || (needs_tuned && !pool->tuned()))
        return fail("plan_apply: this load has no online hybrid take to seed or restart");
      if (plan->hybrid_restart) {
        if (!pool->restart(plan->hybrid_start, plan->hybrid_cap, plan->hybrid_mode > 0 ? plan->hybrid_mode : 0))
          return fail("plan_apply: this load has no online hybrid take to seed or restart");
      } else {
        if (plan->hybrid_mode > 0)
          for (int rows : {1, int(kHybridTakeWideRows)}) pool->set_mode(rows, plan->hybrid_mode == 2);
        if (plan->hybrid_start >= 0 && !pool->seed(plan->hybrid_start))
          return fail("plan_apply: this load has no online hybrid take to seed or restart");
      }
      m->plan_epoch.store(plan->epoch, std::memory_order_relaxed);
    }
    out->epoch = m->plan_epoch.load(std::memory_order_relaxed);
    out->path = !o || (!o->maps_experts() && !o->experts()) ? 0 : o->maps_experts() ? (pool ? 2 : 1) : 3;
    // Under ABI 90, FLYX_EXPERT_ARITHMETIC_PLACEMENT_INVARIANT means cold execution does not pin the
    // gpu_experts split (true for both mapped and Gate 4 hybrid; hybrid is timing-dependent rather than
    // bit-invariant, with any dedicated enum value deferred to ABI 91).
    out->expert_arithmetic = m->cpu_expert_arithmetic ? FLYX_EXPERT_ARITHMETIC_SPLIT_DEPENDENT
                                                     : FLYX_EXPERT_ARITHMETIC_PLACEMENT_INVARIANT;
    if (pool) {
      const HybridTuner::Stats s = pool->tune_stats();
      out->tuned = pool->tuned();
      out->hybrid_cap = s.cap;
      out->hybrid_ceiling = pool->ceiling();
      out->hybrid_low = s.low;
      out->hybrid_high = s.high;
      out->hybrid_visits = s.visits;
      out->hybrid_plain_rounds = s.plain_rounds;
      out->hybrid_mode = hybrid_mode_of(pool, 1);
      out->hybrid_mode_wide = hybrid_mode_of(pool, kHybridTakeWideRows);
      out->hybrid_modes = pool->modes();
      out->hybrid_mode_trials = s.mode_trials;
      out->hybrid_mode_moves = s.mode_moves;
    }
    return 0;
  } catch (const std::exception& e) {
    return fail_exception(e, "plan_apply: ");
  }
}

}  // namespace flyx::cuda
