// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "backends/cuda/runtime/cpu_execution.h"

#include "backends/cuda/backend.h"
#include "backends/cuda/runtime/offload/hybrid_pool.h"

namespace flyx::cuda {
CpuExecution::CpuExecution() = default;
CpuExecution::~CpuExecution() = default;

void CpuExecution::attach(std::unique_ptr<HybridPool> ready, bool down, int k, int n) {
  if (!ready || pool_) throw std::logic_error("CPU workers must be attached exactly once");
  pool_ = std::move(ready);
  down_ = down;
  k_ = k;
  n_ = n;
  dispatch.bind_hybrid_pool(pool_.get());
}

void CpuExecution::stop() {
  dispatch.bind_hybrid_pool(nullptr);
  pool_.reset();
  down_ = false;
  k_ = n_ = 0;
}

void detach_cpu_session(flyx_bmodel* m, const flyx_seq* sequence) {
  if (auto* pool = m->cpu_workers(); pool && sequence && sequence->own.hybrid_box) {
    pool->remove(sequence->own.hybrid_box);
    HybridVisit v{};
    const bool read =
        m && m->verbose && cudaMemcpy(&v, sequence->own.hybrid_visit, sizeof(v), cudaMemcpyDeviceToHost) == cudaSuccess;
    if (read) {
      const auto t = pool->tune_stats();
      std::fprintf(stderr,
                   "flyx-cuda: hybrid cold experts: a session's layer visits handed the CPU %u times, %u of them "
                   "computed by the GPU (late or refused); the online take: %llu answers measured, %llu late, %llu "
                   "slow, raised %llu, lowered %llu, %llu probes, share %d%% to %d%%; cap %d%% (lowest %d%%), %llu "
                   "trials, %llu moved\n",
                   v.handed, v.landed_late, (unsigned long long)t.visits, (unsigned long long)t.late,
                   (unsigned long long)t.slow, (unsigned long long)t.raised, (unsigned long long)t.lowered,
                   (unsigned long long)t.probes, t.low > t.high ? 0 : (t.low * 100 + 127) / 255,
                   (t.high * 100 + 127) / 255, (t.cap * 100 + 127) / 255, (t.cap_low * 100 + 127) / 255,
                   (unsigned long long)t.trials, (unsigned long long)t.moves);
    }
    if (m && m->verbose && pool->timed()) {
      const auto t = pool->tune_stats();
      std::fprintf(stderr,
                   "flyx-cuda: hybrid per token: %llu rounds plain (%.3f s), %llu probes from zero, %llu trials, "
                   "%llu moved, cap %d%%; the trials spent %.3f ms of their budget; mode %s, %llu mode trials, "
                   "%llu moved, the last %d pairs, the other mode %+.2f%% (t %.1f)\n",
                   (unsigned long long)t.plain_rounds, t.plain_ns * 1e-9, (unsigned long long)t.zero_probes,
                   (unsigned long long)t.trials, (unsigned long long)t.moves, (t.cap * 100 + 127) / 255,
                   t.explore_ns * 1e-6, t.whole ? "whole pairs" : "gate|up", (unsigned long long)t.mode_trials,
                   (unsigned long long)t.mode_moves, t.mode_pairs, 100 * t.mode_effect, t.mode_t);
    }
  }
}
}  // namespace flyx::cuda
