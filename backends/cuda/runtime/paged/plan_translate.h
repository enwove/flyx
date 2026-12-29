// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Plan validation, ObjectTable registration, step/piece/slot/clobber translation, and O(1) peak/write-back
// preparation for PagedRuntime (internal to backends/cuda/runtime/paged/).
#pragma once

#include "backends/cuda/runtime/paged/paged_runtime.h"
#include "backends/cuda/runtime/paged/settled_weights.h"
#include "flyx/backend_abi.h"

#include <cstddef>
#include <cstdint>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace flyx::cuda::paged {

struct PlanInput {
  uint32_t phase = 0;  // 0 = prefill, 1 = decode, 2 = place_weights, 3 = reserve_resources
  int32_t rows = 0;
  int32_t pass_rows = 0;
  int32_t sub_rows = 0;
  int32_t order = 0;
  int32_t pull_ahead = 0;
  int32_t stage_ahead = 0;
  uint64_t session_id = 0;
  const flyx_res_object* objects = nullptr;
  uint32_t n_objects = 0;
  const flyx_res_step* steps = nullptr;
  uint32_t n_steps = 0;
  const flyx_res_piece* pieces = nullptr;
  uint32_t n_pieces = 0;
  const flyx_res_piece* pull_before_first = nullptr;
  uint32_t n_pull_before_first = 0;
  const flyx_res_piece* stage_before_first = nullptr;
  uint32_t n_stage_before_first = 0;
  const flyx_res_slot* resident = nullptr;
  uint32_t n_resident = 0;
  const int32_t* clobbers = nullptr;
  uint32_t n_clobbers = 0;
  const flyx_res_piece* resident_spans = nullptr;
  uint32_t n_resident_spans = 0;
  uint64_t stream_arena_bytes = 0;
  uint64_t stream_arena_offset = 0;
  uint64_t carried_prefill_bytes = 0;
  uint64_t max_workspace_bytes = 0;
  uint64_t peak_bytes = 0;
  uint64_t host_peak_bytes = 0;
  uint64_t host_pageable_peak_bytes = 0;
  uint64_t stage_ring_bytes = 0;
  uint64_t device_budget_bytes = 0;
  flyx_res_vmm_cost* out_vmm_cost = nullptr;
  uint32_t* out_active_classes_mask = nullptr;
  uint8_t* out_object_host_tier = nullptr;

  bool prefills() const { return phase == 0u; }
  bool decodes() const { return phase == 1u; }
  bool loads() const { return phase == 2u || phase == 3u; }  // no pass runs on it: it places or reserves
};

struct TranslatedPlan {
  int pull_ahead = 1;
  bool simulate_pools = false;
  // The plan names no weight (StayingWeights): their bindings, holds and contents stay as they are.
  bool weights_stay = false;
  bool ws_active = false;
  bool saw_ws_in_arena = false;
  bool saw_ws_outside_arena = false;
  size_t carried_bytes = 0;
  size_t arena_begin = 0;  // the prefill arena in the pool: [arena_begin, arena_end), the carried bytes first
  size_t arena_end = 0;    // 0 where the plan writes no arena
  size_t prev_arena_mapped = 0;
  size_t arena_mapped_target = 0;
  DeviceBudget device;
  size_t peak_dev_bytes = 0;
  size_t sim_host_peak = 0;
  size_t sim_stage_ring_bytes = 0;
  size_t non_pers_host_peak = 0;
  size_t pers_host_total = 0;

  std::vector<int> manifest_to_table;
  StepLists lists;
  std::unordered_map<int, std::vector<StepPiece>> active_spans_by_tid;

  std::vector<StepPiece> resident;
  std::vector<StepPiece> fixed_resident;
  std::vector<PagedRuntime::PoolSlot> pool_slots;
  std::unordered_set<int> host_read_tids;
  std::unordered_set<int> decode_streamed_tids;  // phase 1: dense_weights kept streamed (decode dense ring)
  std::vector<int> host_read_kv_tids;
  std::unordered_set<int> clobbered_tids;  // phase 0: the objects whose decode slots core lists as overwritten

  bool next_shared_pool_enabled = false;
  // True when this plan changes the decode pool layout; only then is next_decode_layout filled and committed (the
  // runtime keeps its own layout otherwise).
  bool decode_layout_changed = false;
  std::unordered_map<int, PagedRuntime::PoolSlot> next_decode_layout;
  size_t next_decode_pool_end = 0;
  size_t next_prefill_pool_end = 0;
  size_t next_prefill_pool_reach = 0;  // PagedRuntime::prefill_pool_reach_bytes_ after this plan

  std::vector<PagedRuntime::PoolSlot> prev_pool_bindings;
  std::unordered_map<int, PagedRuntime::PoolSlot> prev_pool_by_tid;
  std::unordered_map<int, PagedRuntime::PoolSlot> prev_high_zone_single_copy;
  std::unordered_map<int, PagedRuntime::PoolSlot> high_zone_surviving;
  std::unordered_map<int, size_t> non_pers_max_wb;
  std::unordered_map<int, std::vector<std::pair<size_t, size_t>>> pers_wb_ranges;

  size_t high_zone_surviving_count = 0;
  uint64_t high_zone_surviving_bytes = 0;
};

inline uint64_t fallback_object_key(const flyx_res_object& fo) {
  const uint64_t k = uint64_t(uint8_t(fo.kind)) & 0xFFu;
  const uint64_t ok = uint64_t(uint8_t(fo.owner_kind)) & 0xFFu;
  const uint64_t oi = uint64_t(uint32_t(fo.owner_index)) & 0xFFFFFFu;
  const uint64_t pt = uint64_t(uint32_t(fo.part)) & 0xFFFFFFu;
  return (k << 56) | (ok << 48) | (oi << 24) | pt;
}

inline bool is_kv_or_state_kind(ObjectClass k) {
  return k == ObjectClass::kv_exact || k == ObjectClass::kv_draft || k == ObjectClass::recurrent_state;
}

inline HostTier resolve_retire_host_tier(const ObjectRecord& rec, bool demoting_to_host_read) {
  if (demoting_to_host_read) {
    return ((rec.kind == ObjectClass::expert_group || rec.kind == ObjectClass::kv_exact) &&
            rec.planned_host_tier == HostTier::pageable)
               ? HostTier::pageable
               : HostTier::pinned;
  }
  if (rec.planned_host_tier != HostTier::none) return rec.planned_host_tier;
  return rec.host_tier == HostTier::pageable ? HostTier::pageable : HostTier::pinned;
}

PlanInput layout_to_input(const flyx_res_layout& lay, uint32_t phase, const char* op);
PlanInput pass_to_input(const flyx_res_pass_plan& p, uint32_t phase, const char* op);

// Checks the plan, registers its objects in the table, and works out what its publish needs: the step lists, what stays
// on the device, the pool's next layout, the device and host memory the pass takes, and the weights of the other phase
// that survive it.  Refuses a malformed plan (std::invalid_argument, std::out_of_range, std::logic_error) and one past
// the device's limit (OutOfDeviceMemory).  With `stay`, `plan` is the plan without the weights that stay where they
// are: the checks count them as the whole plan's would.
TranslatedPlan translate_plan(PagedRuntime& rt, const PlanInput& plan, size_t phase0_pool_ceiling,
                              const StayingWeights* stay = nullptr);

}  // namespace flyx::cuda::paged
