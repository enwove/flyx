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
    if (read)
      std::fprintf(stderr,
                   "flyx-cuda: hybrid cold experts: a session's layer visits handed the CPU %u times, %u of them "
                   "computed by the GPU (late or refused)\n",
                   v.handed, v.landed_late);
  }
}
}  // namespace flyx::cuda
