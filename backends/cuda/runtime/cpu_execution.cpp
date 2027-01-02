// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "backends/cuda/runtime/cpu_execution.h"

#include "backends/cuda/backend.h"
#include "backends/cuda/runtime/offload/hybrid_pool.h"

#include <cstddef>
#include <optional>
#include <utility>

namespace flyx::cuda {
CpuExecution::CpuExecution() = default;
CpuExecution::~CpuExecution() = default;

void CpuExecution::attach(std::unique_ptr<HybridPool> ready, int k, int n) {
  if (!ready || pool_) throw std::logic_error("CPU workers must be attached exactly once");
  pool_ = std::move(ready);
  k_ = k;
  n_ = n;
}

void CpuExecution::stop() {
  pool_.reset();
  k_ = n_ = 0;
}

void detach_cpu_session(flyx_bmodel* m, const flyx_seq* sequence) {
  if (auto* pool = m->cpu_workers(); pool && sequence && sequence->own.hybrid_box) {
    pool->remove(sequence->own.hybrid_box);
    HybridVisit v{};
    const bool read = m->verbose && cudaMemcpy(&v, sequence->own.hybrid_visit, offsetof(HybridVisit, cache),
                                              cudaMemcpyDeviceToHost) == cudaSuccess;
    if (read)
      std::fprintf(stderr,
                   "flyx-cuda: hybrid cold experts: a session's layer visits handed the CPU %u times, %u of them "
                   "computed by the GPU (late or refused)\n",
                   v.handed, v.landed_late);
  }
}

void report_split_misses(flyx_seq* s) {
  if (!s || !s->m || !s->m->verbose || !s->m->opt.expert_cache || !s->own.hybrid_box || !s->own.hybrid_visit) return;
  // A failed read invalidates the baseline. Never attribute two replies' misses to the next reply.
  const auto seen = std::exchange(s->reported_visits, std::nullopt);
  CacheSplitStats v{};
  CK(cudaStreamSynchronize(s->st));
  CK(cudaMemcpy(&v, &s->own.hybrid_visit->cache, sizeof(v), cudaMemcpyDeviceToHost));
  s->reported_visits = v;
  if (!seen) return;
  const uint64_t experts = v.experts - seen->experts, copied = v.copied - seen->copied;
  if (!experts && !copied) return;
  const uint32_t visits = v.visits - seen->visits;
  const uint64_t waited = v.waited_ns - seen->waited_ns;
  const uint64_t timeout = v.timeout_wait_ns - seen->timeout_wait_ns;
  const uint64_t refusal = v.refusal_wait_ns - seen->refusal_wait_ns;
  std::fprintf(stderr,
               "flyx-cuda: the reply's expert cache misses: %llu experts taken by the CPU, %llu of them late or refused; "
               "%llu experts copied; %.1f us waited for the CPU on average in %u layer visits; "
               "%u timed out, %u refused; total wait %.3f ms on timeouts, %.3f ms on refusals, %.3f ms on success\n",
               static_cast<unsigned long long>(experts),
               static_cast<unsigned long long>(v.late_experts - seen->late_experts),
               static_cast<unsigned long long>(copied), visits ? double(waited) / 1e3 / visits : 0.0, visits,
               v.timeouts - seen->timeouts, v.refusals - seen->refusals, double(timeout) / 1e6, double(refusal) / 1e6,
               double(waited - timeout - refusal) / 1e6);
}
}  // namespace flyx::cuda
