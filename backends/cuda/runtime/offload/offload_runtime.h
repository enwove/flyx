// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstddef>
#include <cstdio>
#include <memory>
#include <shared_mutex>
#include <cuda_runtime_api.h>

#include "backends/cuda/runtime/offload/offload_stats.h"

struct flyx_bmodel;
struct flyx_seq;
namespace flyx::cuda {
struct LayerRing;
struct ColdWorkspace;
class ExpertAddressSpace;
class HybridPool;

class OffloadRuntime {
 public:
  OffloadRuntime();
  ~OffloadRuntime();
  bool allows_graphs() const { return !layers_ && !cold_; }
  bool allows_batched_rounds() const { return allows_graphs(); }
  void on_session_open(flyx_bmodel* m, cudaStream_t stream = nullptr);
  void on_session_close(flyx_bmodel* m, const flyx_seq* sequence = nullptr);
  void maintain(flyx_bmodel* m);
  // A prompt's last pass has run: `decode_limit` tokens at most may follow it (negative: not known), and
  // `context_room` tokens remain before max_ctx (negative: not known).
  void finish_prompt(cudaStream_t stream, int decode_limit, int context_room = -1);
  // A round is about to be submitted on `stream` (ExpertAddressSpace::start_rounds).
  void start_rounds(cudaStream_t stream);
  // A request's begin (1) or end (0), or the sole open request's prefill quiescence barrier (2): false where the
  // barrier was not set (another request open, or no mapped residency to move), true otherwise.
  bool request_boundary(int begin, cudaStream_t stream);
  // set_expert_residency (ABI 62): 1 refused (a request open), 2 never for this load (no mapped experts), 0 moved
  // (experts -1: would move, nothing moved).
  int set_expert_residency(flyx_bmodel* m, int experts, flyx_residency_cost* out);
  // The hybrid cold experts' workers (mapped experts with option expert_hybrid): null without them.
  HybridPool* hybrid() const;
  void hybrid_wake() const;
  // Shared while a pass or round is enqueued (ExpertAddressSpace::reading); empty without mapped experts.
  std::shared_lock<std::shared_mutex> expert_reads();
  void report(FILE* file);
  void count_fully_resident(size_t routes);
  ExpertAddressSpace& mapped_experts();
  bool maps_experts() const { return bool(mapped_); }
  uint64_t gather_gen() const;
  bool wraps_node(size_t block) const;
  auto lease_node(int block, bool round, cudaStream_t compute);
  LayerRing& init_layers(size_t blocks, bool bounce);
  LayerRing* layers() const { return layers_.get(); }
  ColdWorkspace* experts() const { return cold_.get(); }
  void init_experts(flyx_bmodel* m, const struct OffloadPlan& plan);

 private:
  static void maintain_locked(flyx_bmodel* m, ColdWorkspace& ws);
  OffloadStats stats_;
  std::unique_ptr<ExpertAddressSpace> mapped_;
  std::unique_ptr<LayerRing> layers_;
  std::unique_ptr<ColdWorkspace> cold_;
};

}  // namespace flyx::cuda
