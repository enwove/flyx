// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// PlanAllocator: compiles a UnifiedPlan into a backend-ready FlatResourcePlan (walk + StreamArena static packing,
// zero in-pass VMM), caches compiled plans across rounds/requests, and applies incremental resident delta updates
// through flyx_backend_api::set_resource_plan (leveraging PagedRuntime's shared pre-mapped phase pool).
#pragma once

#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "core/interfaces/model_tree.h"
#include "core/plan/resource_walk.h"
#include "core/plan/stream_arena.h"
#include "core/plan/unified_planner.h"
#include "flyx/backend_abi.h"

namespace flyx::exec {

struct AllocateRequest {
  const flyx_backend_api* api = nullptr;
  flyx_bmodel* bmodel = nullptr;
  const interfaces::BoundModelTree* bound_model = nullptr;
  const plan::UnifiedPlan* plan = nullptr;
  plan::WorkBatch work;
  uint32_t active_classes_mask = ~0u;
  std::optional<plan::VmmCostModel> vmm_cost;
  uint64_t held_granule_bytes = 2ull << 20;
  bool include_lent_in_arena = true;
  bool seed_only = false;  // true: ABI 107 phase=4 load-time seed of R_home without moving weights yet
  plan::BuildManifestForRequestFn build_manifest;
};

struct PreparedExecution {
  bool ok = false;
  bool cache_hit = false;
  bool already_active = false;  // true on steady decode rounds 2..N: 0 compile, 0 moves, 0 set_resource_plan calls
  int phase = 0;                // 0 = streamed/wide pass, 1 = steady/decode
  uint64_t layout_hash = 0;
  plan::HandPlanShape shape;
  std::vector<plan::LayerResidency2D> layers;
  std::vector<uint64_t> host_read_keys;
  uint32_t out_active_classes_mask = 0;
  std::string error;
};

class PlanAllocator {
 public:
  // Prepare the backend for `req.plan`:
  //   - Steady fast path: already active & cache hit -> returns immediately (0 compile, 0 moves, 0 VMM).
  //   - Cache miss: emits manifest -> walk() (Last-Consumer release) -> StreamArena packing -> FlatResourcePlan.
  //   - Publishes delta residency via api->set_resource_plan (preserving shared_phase_pool high-zone weights).
  PreparedExecution prepare(const AllocateRequest& req);

  // Reset all cached compiled plans and active-state tracking (called on model reload / close).
  void clear();

  // Invalidate only the tracked active phase when an external Engine::publish_* path directly
  // called set_resource_plan, without dropping compiled plans or session keys.
  void invalidate_active_phase() { active_phase_ = -1; }

  // Seed session-wide pinned and off-GPU weight keys (from load-time R_home) so prefill passes never
  // re-tier host_read decode weights to pageable or drop host copies needed when transitioning back to decode.
  void seed_session_keys(const std::unordered_set<uint64_t>& pinned_keys,
                         const std::unordered_set<uint64_t>& other_phase_off_gpu_keys);

  // Record the exact set of weight keys whose HostSlabs were allocated as pageable at load (phase=2).
  // Any later phase=0/phase=1 plan honors these exact tiers (updating automatically when host_read triggers B2 re-tier).
  void seed_host_pageable_keys(const std::unordered_set<uint64_t>& pageable_keys);

  // Current active state tracked by the allocator (fed back into UnifiedPlanner's RuntimeStateSnapshot).
  int active_phase() const { return active_phase_; }
  bool active_kv_indexed() const { return active_kv_indexed_; }
  uint64_t active_layout_hash() const { return active_layout_hash_; }
  const std::vector<plan::LayerResidency2D>& active_layers() const { return active_layers_; }
  const std::unordered_set<uint64_t>& active_resident_keys() const { return active_resident_keys_; }
  const std::unordered_set<uint64_t>& last_decode_resident_keys() const { return last_decode_resident_keys_; }
  const std::unordered_set<uint64_t>& session_pinned_keys() const { return session_pinned_keys_; }
  bool host_tiers_fixed() const { return has_fixed_host_tiers_; }
  const std::unordered_set<uint64_t>& host_pageable_keys() const { return host_pageable_keys_; }

  uint64_t compile_cache_hits() const { return compile_hits_; }
  uint64_t compile_cache_misses() const { return compile_misses_; }
  uint64_t fast_path_skips() const { return fast_path_skips_; }

 private:
  struct CompileKey {
    const flyx_bmodel* bm = nullptr;
    uint64_t layout_hash = 0;
    int phase = 0;
    bool kv_indexed = false;
    int rows = 0;
    int pass_rows = 0;
    int sub_rows = 0;
    int order = 0;
    int64_t pos_begin = 0;
    int64_t context = 0;
    uint64_t session_id = 0;
    uint32_t active_classes_mask = 0;
    uint64_t host_tiers_version = 0;
    bool operator==(const CompileKey&) const = default;
  };
  struct CompileKeyHash {
    size_t operator()(const CompileKey& k) const noexcept;
  };

  struct CompiledEntry {
    plan::FlatResourcePlan flat;
    std::vector<uint64_t> host_read_keys;
    std::vector<uint64_t> pageable_host_keys;
    bool pos_invariant = false;
  };

  std::unordered_map<CompileKey, CompiledEntry, CompileKeyHash> cache_;
  const flyx_bmodel* active_bm_ = nullptr;
  int active_phase_ = -1;
  bool active_kv_indexed_ = false;
  uint64_t active_layout_hash_ = 0;
  int active_rows_ = 0;
  int64_t active_pos_begin_ = -1;
  bool active_pos_invariant_ = false;
  uint64_t active_session_id_ = 0;
  std::vector<plan::LayerResidency2D> active_layers_;
  std::unordered_set<uint64_t> active_resident_keys_;
  std::unordered_set<uint64_t> last_decode_resident_keys_;
  std::unordered_set<uint64_t> session_pinned_keys_;
  std::unordered_set<uint64_t> other_phase_off_gpu_keys_;
  bool has_fixed_host_tiers_ = false;
  std::unordered_set<uint64_t> host_pageable_keys_;
  uint64_t host_tiers_version_ = 0;

  uint64_t compile_hits_ = 0;
  uint64_t compile_misses_ = 0;
  uint64_t fast_path_skips_ = 0;
};

}  // namespace flyx::exec
