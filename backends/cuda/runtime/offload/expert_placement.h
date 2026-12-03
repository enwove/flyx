// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#pragma once
#include "backends/cuda/runtime/offload/cold_driver.h"
#include "backends/cuda/runtime/offload/cold_pool.h"
#include "backends/cuda/runtime/offload/expert_store.h"
#include "backends/cuda/runtime/offload/offload_plan.h"
#include "backends/cuda/runtime/offload/offload_stats.h"
#include "backends/cuda/runtime/row_pool.h"
#include "backends/cuda/runtime/offload/expert_order.h"

namespace flyx::cuda {
// Own the mutable planes as a projection pair. A MoeBlock's kernel-facing ExpertMat views stay read-only.
struct ExpertResidency {
  explicit ExpertResidency(const MoeBlock& f);
  std::shared_ptr<ColdMatrix> gate_up, up, down;
  ExpertOrder order;
  int top_k = 0, visits = 1;  // a token's visits of the layer: a program can visit one layer's weights twice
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
  // A layer-major pass's MoE node (hybrid_hold_prefill): the layer's cold gate|up banks in staging slot 0 and its down
  // banks in slot 1, in the archive's order, for all its sub-passes.
  struct LayerHold {
    const MoeBlock* f = nullptr;
    std::unique_ptr<StagingRing<2>::Pipeline> pipe;
    uint8_t* dev[2] = {};
    bool waited[2] = {};
  } layer_hold;
  std::map<const ColdMatrix*, ExpertResidency> placements;
  size_t sessions = 0;
  bool pending_counts = false, failed = false;
  // A user's request has begun (request_boundary): from then on prompt passes' routes move experts.  The load's own
  // calibration passes, which differ between plain decoding and speculation, come before it and move none.
  bool user_started = false;
  // submit_mutex: the GPU side of visits (the owner's fence, the tickets, the host-mapped buffers they fill), taken
  // before mutex: the host side (the host buffers, placements, counters), which the driver takes for each of its
  // visits.  A thread that computes a visit itself or touches the host buffers first drains the driver.
  std::mutex submit_mutex, mutex;
  int *ids = nullptr, *resident_ids = nullptr, *mapped_ids = nullptr;
  float *mapped_input = nullptr, *mapped_output = nullptr;
  uint32_t *ticket = nullptr, *mapped_ticket = nullptr;
  uint32_t *published = nullptr, *mapped_published = nullptr;  // expert_cpu_handoff: the CPU's rows are written
  uint32_t next_ticket = 0;
  float *input = nullptr, *cpu_slots = nullptr, *gpu_slots = nullptr, *ones = nullptr;
  std::vector<float> act, up_input;
  std::vector<ColdQ8> gu_q8, up_q8, down_q8;
  std::vector<int> cold;
  CudaEvent ready, handoff, timer[5];
  const flyx_seq* owner_sequence = nullptr;
  cudaStream_t owner = nullptr;  // live sequence stream, protected by submit_mutex; cleared before sequence destruction
  // expert_cpu_driver: a decode round's visits' host side on its own thread (cold_driver.h); null without the handoff.
  std::unique_ptr<ColdDriver> driver;
  ~ColdWorkspace() {
    driver.reset();  // every queued visit released, before the buffers it writes go
    if (ready) cudaEventSynchronize(ready);
  }
};

// The driver's visit (hybrid_moe.cpp): its cold rows, as the launching thread computes them.
void cold_visit_host(ColdWorkspace& ws, const ColdDriver::Visit& v, double waited);

}  // namespace flyx::cuda
