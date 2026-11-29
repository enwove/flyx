// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#pragma once
#include "backends/cuda/runtime/offload/cold_pool.h"
#include "backends/cuda/runtime/offload/expert_store.h"
#include "backends/cuda/runtime/offload/offload_plan.h"
#include "backends/cuda/runtime/offload/offload_stats.h"
#include "backends/cuda/runtime/row_pool.h"
#include "backends/cuda/runtime/offload/expert_order.h"

namespace flyx::cuda {
// Own the mutable planes as a projection pair. A MoeBlock's kernel-facing ExpertMat views stay read-only.
struct ExpertResidency {
  explicit ExpertResidency(const MoeBlock& f) : gate_up(f.cold_gu), down(f.cold_down), order(f.n_experts) {}
  std::shared_ptr<ColdMatrix> gate_up, down;
  ExpertOrder order;
  int* slots = nullptr;
  uint32_t* counts = nullptr;
};

struct ColdWorkspace {
  ColdWorkspace(size_t threads, OffloadStats& stats) : stats(stats), pool(threads, true) {}
  OffloadStats& stats;
  RowPool pool;
  std::unique_ptr<ColdPool> cold_pool;  // expert_cpu_pool: a visit's projections on these workers instead
  StagingRing<2> staging;
  size_t next_slot = 0;
  std::map<const ColdMatrix*, ExpertResidency> placements;
  std::map<int, std::vector<uint64_t>> global_scores;
  size_t sessions = 0;
  bool pending_counts = false, failed = false;
  // A user's request has begun (request_boundary): from then on prompt passes' routes move experts.  The load's own
  // calibration passes, which differ between plain decoding and speculation, come before it and move none.
  bool user_started = false;
  std::mutex mutex;
  int *ids = nullptr, *resident_ids = nullptr, *mapped_ids = nullptr;
  float *mapped_input = nullptr, *mapped_output = nullptr;
  uint32_t *ticket = nullptr, *mapped_ticket = nullptr;
  uint32_t *published = nullptr, *mapped_published = nullptr;  // expert_cpu_handoff: the CPU's rows are written
  uint32_t next_ticket = 0;
  float *input = nullptr, *cpu_slots = nullptr, *gpu_slots = nullptr, *ones = nullptr;
  std::vector<float> act;
  std::vector<ColdQ8> gu_q8, down_q8;
  std::vector<uint16_t> gu16, down16;  // bfloat16 copies of the inputs for HalfDot kernels (expert_cpu_kernels)
  std::vector<int> cold;
  CudaEvent ready, handoff, timer[5];
  const flyx_seq* owner_sequence = nullptr;
  cudaStream_t owner = nullptr;  // live sequence stream, protected by mutex; cleared before sequence destruction
  ~ColdWorkspace() {
    if (ready) cudaEventSynchronize(ready);
  }
};

}  // namespace flyx::cuda
