// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "backends/cuda/runtime/cpu_execution.h"

#include "backends/cuda/backend.h"
#include "backends/cuda/runtime/offload/hybrid_pool.h"
#include "backends/cuda/runtime/paged/paged_weights_state.h"

#include <cstddef>
#include <utility>

namespace flyx::cuda {
CpuExecution::CpuExecution() = default;
CpuExecution::~CpuExecution() = default;

void CpuExecution::attach(std::unique_ptr<HybridPool> ready, bool down, int k, int n) {
  if (!ready || pool_) throw std::logic_error("CPU workers must be attached exactly once");
  pool_ = std::move(ready);
  down_ = down;
  k_ = k;
  n_ = n;
}

void CpuExecution::stop() {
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
    if (read)
      std::fprintf(stderr,
                   "flyx-cuda: hybrid cold experts: a session's layer visits handed the CPU %u times, %u of them "
                   "computed by the GPU (late or refused)\n",
                   v.handed, v.landed_late);
  }
}

void report_split_misses(flyx_seq* s) {
  if (!s || !s->m || !s->m->verbose || !s->own.hybrid_box || !s->own.hybrid_visit || !paged::cache_split_asked(s->m))
    return;
  HybridVisit v{};
  CK(cudaStreamSynchronize(s->st));
  CK(cudaMemcpy(&v, s->own.hybrid_visit, offsetof(HybridVisit, pair), cudaMemcpyDeviceToHost));
  const HybridVisit seen = std::exchange(s->reported_visits, v);
  const uint64_t experts = v.experts - seen.experts, copied = v.copied - seen.copied;
  if (!experts && !copied) return;
  const uint32_t visits = v.handed - seen.handed;
  std::fprintf(stderr,
               "flyx-cuda: the reply's expert cache misses: %llu experts taken by the CPU, %llu of them late or refused; "
               "%llu experts copied; %.1f us waited for the CPU on average in %u layer visits\n",
               static_cast<unsigned long long>(experts),
               static_cast<unsigned long long>(v.late_experts - seen.late_experts),
               static_cast<unsigned long long>(copied),
               visits ? double(v.waited_ns - seen.waited_ns) / 1e3 / visits : 0.0, visits);
}
}  // namespace flyx::cuda
