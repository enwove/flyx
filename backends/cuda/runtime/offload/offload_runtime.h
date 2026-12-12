// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstddef>
#include <cstdio>
#include <memory>
#include <shared_mutex>
#include <cuda_runtime_api.h>

#include "backends/cuda/runtime/offload/cold_work_executor.h"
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
  bool allows_graphs() const;
  bool allows_batched_rounds() const { return allows_graphs(); }
  void on_session_open(flyx_bmodel* m, cudaStream_t stream = nullptr);
  void on_session_close(flyx_bmodel* m, const flyx_seq* sequence = nullptr);
  void maintain(flyx_bmodel* m);
  // A prompt's last pass has run: `decode_limit` tokens at most may follow it (negative: not known), and
  // `context_room` tokens remain before max_ctx (negative: not known).
  void finish_prompt(cudaStream_t stream, int decode_limit, int context_room = -1);
  // A round is about to be submitted on `stream` (ExpertAddressSpace::start_rounds).
  void start_rounds(cudaStream_t stream);
  void report_first_decode_routes(int rounds);
  // A request's begin (1) or end (0), or the sole open request's prefill quiescence barrier (2): false where the
  // barrier was not set (another request open, or no mapped residency to move), true otherwise.
  bool request_boundary(int begin, cudaStream_t stream);
  // set_expert_residency (ABI 62): 1 refused (a request open), 2 never for this load (no mapped experts), 0 moved
  // (experts -1: would move, nothing moved).
  int set_expert_residency(flyx_bmodel* m, int experts, flyx_residency_cost* out);
  // A failure in the host side of sequence's round visits (expert_cpu_driver, cold_driver.h) since the last call:
  // thrown here, once.
  void take_cold_error(const flyx_seq* sequence);
  // Whether take_cold_error would throw now; it takes nothing.
  bool cold_error_pending(const flyx_seq* sequence);
  void reset_cold_driver(const flyx_seq* sequence);
  // expert_cold_routes (ABI 66): entries written, 0 without mapped experts or the CPU path's placement.
  int expert_cold_routes(int rows, double* out, int n_out);
  // The hybrid cold experts' workers (mapped experts or paged ComputeTarget::cpu): null without them.
  HybridPool* hybrid() const;
  bool has_hybrid_down() const;
  bool has_dynamic_hybrid_down() const;
  int hybrid_K() const;
  int hybrid_N() const;
  void set_paged_hybrid(HybridPool* pool, bool has_down, int hybrid_K, int hybrid_N);
  void hybrid_wake(bool hands_off = true) const;  // HybridPool::wake
  // Shared while a pass or round is enqueued (ExpertAddressSpace::reading); empty without mapped experts.
  std::shared_lock<std::shared_mutex> expert_reads();
  void report(FILE* file);
  void count_fully_resident(size_t routes);
  // Decode rounds since load (the plan chooser, plan_facts): routed (row, expert) pairs and the cold ones; the CPU
  // path's cold bytes and seconds; resident experts a layer, mean over the offloaded layers (0: not known).
  // cpu_path_cold: on the mapped path, of its routes the ones the CPU path's placement would have missed (0 there).
  void decode_counts(uint64_t* pairs, uint64_t* cold, uint64_t* cpu_bytes, double* cpu_seconds, double* resident,
                     uint64_t* cpu_path_cold) const;
  // What a switch of the cold path redoes, as this load timed it (plan_facts): the CPU path's pool start and expert
  // exchanges, the mapped path's page redistributions past the load's.
  void switch_counts(double* pool_seconds, double* exchange_seconds, uint64_t* exchanges, double* redistribute_seconds,
                     uint64_t* pages) const;
  ExpertAddressSpace& mapped_experts();
  bool maps_experts() const { return bool(mapped_); }
  // The unified cold-path interface (cold_work_executor.h): the per-layer cold-execution policies and the single entry
  // point the runner consults for a layer visit's dispatch (plan_work). Set from the backend options at open.
  ColdWorkExecutor& cold_executor() { return cold_executor_; }
  const ColdWorkExecutor& cold_executor() const { return cold_executor_; }
  uint64_t gather_gen() const;
  bool wraps_node(size_t block) const;
  auto lease_node(int block, bool round, cudaStream_t compute);
  LayerRing& init_layers(size_t blocks, bool bounce);
  LayerRing* layers() const { return layers_.get(); }
  ColdWorkspace* experts() const { return cold_.get(); }
  int cold_expert_host_copy(const struct MoeBlock& moe, int expert) const;
  int cold_router_hits(const struct MoeBlock& moe, uint64_t* out_distinct, uint64_t* out_rows, uint64_t* per_expert,
                       int32_t n_per_expert) const;
  void init_experts(flyx_bmodel* m, const struct LoadLayout& plan);
  // Populate per-layer ColdLayerSplit and bind HybridPool slots for every MoE block at load.
  void init_cold_executor(flyx_bmodel* m);

 private:
  static void maintain_locked(flyx_bmodel* m, ColdWorkspace& ws);
  void place_from_profile(flyx_bmodel* m, const struct LoadLayout& plan);
  OffloadStats stats_;
  ColdWorkExecutor cold_executor_;
  std::unique_ptr<ExpertAddressSpace> mapped_;
  std::unique_ptr<LayerRing> layers_;
  std::unique_ptr<ColdWorkspace> cold_;
  HybridPool* paged_hybrid_ = nullptr;
  bool paged_hybrid_down_ = false;
  int paged_hybrid_K_ = 0;
  int paged_hybrid_N_ = 0;
};

}  // namespace flyx::cuda
