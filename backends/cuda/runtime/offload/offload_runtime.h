// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <map>
#include <memory>
#include <shared_mutex>
#include <cuda_runtime_api.h>

#include "backends/cuda/runtime/offload/expert_profile.h"
#include "backends/cuda/runtime/offload/offload_stats.h"

struct flyx_bmodel;
struct flyx_seq;
namespace flyx::cuda {
struct LayerRing;
struct ColdWorkspace;
class ExpertAddressSpace;
class HybridPool;
struct ColdMatrix;

class OffloadRuntime {
 public:
  OffloadRuntime();
  ~OffloadRuntime();
  bool allows_graphs() const { return !layers_ && !cold_; }
  bool allows_batched_rounds() const { return allows_graphs(); }
  void on_session_open(flyx_bmodel* m, cudaStream_t stream = nullptr);
  void on_session_close(flyx_bmodel* m, const flyx_seq* sequence = nullptr);
  void maintain(flyx_bmodel* m);
  void finish_prompt(cudaStream_t stream);
  void request_boundary(bool begin, cudaStream_t stream);
  // The hybrid cold experts' workers (mapped experts with option expert_hybrid): null without them.
  HybridPool* hybrid() const;
  void hybrid_wake() const;
  // Shared while a pass or round is enqueued (ExpertAddressSpace::reading); empty without mapped experts.
  std::shared_lock<std::shared_mutex> expert_reads();
  void report(FILE* file);
  void count_fully_resident(size_t routes);
  ExpertAddressSpace& mapped_experts();
  bool maps_experts() const { return bool(mapped_); }
  bool wraps_node(size_t block) const;
  auto lease_node(int block, bool round, cudaStream_t compute);
  LayerRing& init_layers(size_t blocks, bool bounce);
  LayerRing* layers() const { return layers_.get(); }
  ColdWorkspace* experts() const { return cold_.get(); }
  void init_experts(flyx_bmodel* m, const struct OffloadPlan& plan);
  // A CPU-path MoE layer (expert_direct=0), named as the mapped path names its layers: the profile's key, in the same
  // order and fingerprint (ExpertAddressSpace::attach), so expert_cpu_profile can place its experts from that file.
  void note_cold_layer(const ColdMatrix* gate_up, int gate, int down, const std::array<const flyx_tensor_view*, 4>& views);

 private:
  static void maintain_locked(flyx_bmodel* m, ColdWorkspace& ws);
  void place_from_profile(flyx_bmodel* m);
  std::map<std::pair<int, int>, const ColdMatrix*> cold_layers_;
  uint64_t cold_fingerprint_ = kFingerprintSeed;
  OffloadStats stats_;
  std::unique_ptr<ExpertAddressSpace> mapped_;
  std::unique_ptr<LayerRing> layers_;
  std::unique_ptr<ColdWorkspace> cold_;
};

}  // namespace flyx::cuda
