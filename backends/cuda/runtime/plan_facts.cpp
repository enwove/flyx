// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The plan chooser's figures (flyx_plan_facts, ABI 61): the loaded cold-expert choice, the machine's rates for every
// candidate choice (one expert_path probe, cached per machine), the shared DDR envelope where the load probed it, and
// the loaded path's decode counters.  It reads; nothing here changes what runs.
#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <string>

#include "backends/cuda/backend.h"
#include "backends/cuda/runtime/offload/expert_path.h"
#include "backends/cuda/runtime/offload/hybrid_pool.h"
#include "backends/cuda/runtime/offload/mapped_experts.h"
#include "backends/cuda/runtime/offload/offload_runtime.h"

namespace flyx::cuda {
namespace {
// The hybrid's mode on this load: whole pairs where expert_hybrid=2 runs (the exact SiTU: mapped_experts.cpp's
// hybrid_down), else gate|up.  Per load: the round graphs are built for it.
int hybrid_mode_of(const flyx_bmodel* m) {
  return m->opt.expert_hybrid >= 2 && m->opt.kernels.moe_situ == kSituExact ? 2 : 1;
}
}  // namespace

int plan_facts(flyx_bmodel* m, flyx_plan_facts* out) {
  if (!m || !out) return -1;
  *out = {};
  const OffloadRuntime* o = m->offload.get();
  if (!o || (!o->maps_experts() && !o->experts())) return 0;  // nothing offloaded: no choice to report
  try {
    out->path = o->maps_experts() ? (o->hybrid() ? 2 : 1) : 3;
    out->hybrid_mode = out->path == 2 ? hybrid_mode_of(m) : 0;
    out->choice = 1;
    out->rounds = nvfp4_rounds_of(m->opt.kernels);
    out->cpu_gpu_order = m->opt.expert_cpu_gpu_order;
    out->exact_situ = m->opt.kernels.moe_situ == kSituExact;
    const PathRates r = expert_path_rates(m->opt);
    out->machine = expert_path_machine_key(m->opt);
    out->link = r.link * 1e9;
    out->cpu_dot[0] = r.cpu_ggml * 1e9;
    out->cpu_dot[1] = r.cpu_gpu * 1e9;
    out->hybrid_dot[kNvfp4RoundsVec] = r.exact_vec * 1e9;
    out->hybrid_dot[kNvfp4RoundsQ8] = r.exact_q8 * 1e9;
    out->cpu_threads = r.cpu_threads;
    out->hybrid_threads = r.hybrid_threads;
    out->n_ddr = int32_t(std::min<size_t>(m->ddr.points.size(), FLYX_MAX_DDR_POINTS));
    for (int i = 0; i < out->n_ddr; ++i) {
      out->ddr[i].cpu_threads = m->ddr.points[size_t(i)].cpu_threads;
      out->ddr[i].gpu_read = m->ddr.points[size_t(i)].gpu_read;
      out->ddr[i].cpu_read = m->ddr.points[size_t(i)].cpu_read;
    }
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
    out->graph_captures = m->graph_captures.load(std::memory_order_relaxed);
    out->capture_seconds = double(m->graph_capture_ns.load(std::memory_order_relaxed)) * 1e-9;
    return 0;
  } catch (const std::exception& e) {
    return fail(std::string("plan_facts: ") + e.what());
  }
}

int plan_apply(flyx_bmodel* m, const flyx_cold_plan* plan, flyx_cold_state* out) {
  if (!m || !out) return -1;
  *out = {};
  out->hybrid_cap = out->hybrid_ceiling = -1;
  const OffloadRuntime* o = m->offload.get();
  HybridPool* pool = o ? o->hybrid() : nullptr;
  try {
    if (plan) {
      if (plan->hybrid_mode > 0 && (!pool || plan->hybrid_mode != hybrid_mode_of(m)))
        return fail("plan_apply: the hybrid's mode is the load's (another needs another load)");
      const bool ok = !pool                ? false
                      : plan->hybrid_restart ? pool->restart(plan->hybrid_start, plan->hybrid_cap)
                      : plan->hybrid_start < 0 || pool->seed(plan->hybrid_start);
      if (!ok) return fail("plan_apply: this load has no online hybrid take to seed or restart");
      m->plan_epoch.store(plan->epoch, std::memory_order_relaxed);
    }
    out->epoch = m->plan_epoch.load(std::memory_order_relaxed);
    out->path = !o || (!o->maps_experts() && !o->experts()) ? 0 : o->maps_experts() ? (pool ? 2 : 1) : 3;
    if (pool) {
      const HybridTuner::Stats s = pool->tune_stats();
      out->tuned = pool->tuned();
      out->hybrid_cap = s.cap;
      out->hybrid_ceiling = pool->ceiling();
      out->hybrid_low = s.low;
      out->hybrid_high = s.high;
      out->hybrid_visits = s.visits;
      out->hybrid_plain_rounds = s.plain_rounds;
      out->hybrid_mode = hybrid_mode_of(m);
      out->hybrid_modes = 1 << out->hybrid_mode;
    }
    return 0;
  } catch (const std::exception& e) {
    return fail(std::string("plan_apply: ") + e.what());
  }
}

}  // namespace flyx::cuda
