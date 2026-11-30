// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#pragma once
#include <map>
#include <string>
#include <utility>

#include "backends/cuda/runtime/offload/expert_store.h"
#include "backends/cuda/runtime/offload/layer_ring.h"
#include "backends/cuda/runtime/offload/expert_order.h"

namespace flyx::cuda {
// The mapped path's split of a group of MoE layers (equal experts and routes, in eviction order: the larger
// projections first): each layer's cold experts at `gpu_experts` a layer.  The load sizes each layer's pages by it
// (plan_offload), and a residency change at quiescence moves the pages to it (ExpertAddressSpace::set_resident).
std::vector<int> mapped_cold_split(int experts, int routed, size_t layers, int gpu_experts);
struct ExpertGroup {
  int experts = 0, routed = 0;
  std::vector<std::pair<int, int>> layers;  // (gate|up, down) weights, in eviction order
};

struct OffloadPlan {
  StreamEstimate stream;
  ColdShape cold;
  std::vector<char> experts;
  std::vector<int> hot; // resident slots of each physical expert projection
  std::vector<ExpertGroup> groups;  // the mapped path's, split by mapped_cold_split
  std::vector<int> placement_blocks;
  std::vector<std::pair<int, int>> placement_weights;  // placement_blocks' gate|up and down weights
  // expert_cpu_profile (CPU path): the local decode profile's routes of each offloaded layer, by its gate|up and down
  // weights (read once, here: the plan and the placement at load take the same reading); empty where none was read.
  std::map<std::pair<int, int>, std::vector<uint64_t>> cpu_profile;
  std::array<size_t, 2> prefill_slots{};
  size_t largest_plane = 0;
  size_t resident_expert_bytes = 0, workspace_bytes = 0;
  size_t pinned_bytes = 0, pageable_bytes = 0;
  bool bounce_layers = false, direct = false;
  // Where cold experts take the CPU path (cold.pairs: the CPU's arithmetic, so the tokens depend on the split), why:
  // expert_direct=0, or what keeps them off mapped pages (the driver's VMM, the pinned budget, a plane under its
  // granularity).  Empty otherwise.
  std::string cpu_why;
  void fit_pinned(uint64_t budget);
};
OffloadPlan plan_offload(const flyx_model_desc& desc, const BackendOptions& options);
uint64_t query_pinned_budget(const BackendOptions& options);
}  // namespace flyx::cuda
