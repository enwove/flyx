// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include <algorithm>
#include <cstdint>
#include <unordered_map>
#include <utility>

#include "core/plan/unified_planner.h"

namespace flyx::exec {

// After packing, retain the width just exercised by calibration until the first real prompt
// supplies its own size. Reserving a maximum-width arena here can evict the new device groups.
inline int load_prefill_rows(int explicit_rows, int max_prefill, int calibration_rows) {
  const int automatic = calibration_rows > 0 ? calibration_rows : 16384;
  return std::min(max_prefill, explicit_rows > 0 ? explicit_rows : automatic);
}

// The first prefill and the load manifest can have different orders and different object IDs.
// Only a complete, identically packed group can be delivered to the device in advance. Never
// add it to the session's required residents: a subsequent plan may demote it to either host tier.
inline size_t place_initial_experts(const interfaces::ResourceManifest& load, const plan::UnifiedPlan& prefill,
                                    const std::unordered_map<uint64_t, uint64_t>& capacity,
                                    const plan::WalkOptions& options, uint64_t device_room, plan::WalkPlan& placement) {
  if (!prefill.ok || prefill.phase != 0 || !prefill.manifest || !device_room ||
      placement.keep.size() != load.objects.size())
    return 0;
  const auto& src = *prefill.manifest;
  if (prefill.walk_plan.keep.size() != src.objects.size()) return 0;
  using interfaces::ObjectKind;
  std::unordered_map<uint64_t, const interfaces::ResourceObject*> groups;
  for (const auto& o : src.objects) {
    if (o.kind != ObjectKind::expert_group || !o.key || !o.bytes || !o.expert_count) continue;
    if (o.id < 0 || size_t(o.id) >= src.objects.size()) return 0;
    if (prefill.walk_plan.keep[size_t(o.id)] == plan::Keep::resident && !groups.emplace(o.key, &o).second) return 0;
  }
  if (groups.empty()) return 0;

  plan::WalkPlan trial = placement;
  if (trial.ownership.empty())
    trial.ownership.assign(load.objects.size(), plan::OwnershipPolicy::keep_host_for_streaming);
  if (trial.ownership.size() != load.objects.size()) return 0;
  // Phase 2 reserves virtual space for the largest serving pass, but executes no steps. Only
  // resident objects need physical pages now. Charge each independently, also safe for groups
  // packed together in a pool. Every actual pass is admitted separately with its own workspace.
  interfaces::ResourceManifest reservation;
  reservation.objects = load.objects;
  for (auto& o : reservation.objects) {
    if (const auto it = capacity.find(o.key); it != capacity.end()) o.bytes = std::max(o.bytes, it->second);
  }
  const auto fixed = plan::walk(reservation, trial, options);
  if (!fixed.valid || fixed.held_peak_bytes >= device_room) return 0;
  const uint64_t gran = options.vmm ? options.vmm->granule_bytes : options.held_granule_bytes;
  if (!gran) return 0;
  // When pack_resident_weights_in_pool is enabled (the production CUDA paged pool), first-pack single_copy
  // expert groups pack contiguously at 256-byte alignment in the shared device pool so only the combined pool
  // total (plus the initial prefill's transient streaming arena) rounds up to VMM granule granularity.
  // Otherwise each group takes its own standalone granule-rounded mapping.
  const uint64_t pool_room = device_room - fixed.held_peak_bytes;
  const bool packed_pool = options.pack_resident_weights_in_pool;
  const uint64_t transient_arena = packed_pool ? ((prefill.walk_result.stream_arena_bytes + 255ull) & ~255ull) : 0ull;
  uint64_t pool_bytes = transient_arena;
  uint64_t standalone_held = 0;
  size_t placed = 0;
  for (const auto& o : load.objects) {
    if (o.kind != ObjectKind::expert_group) continue;
    const auto it = groups.find(o.key);
    const auto cap = capacity.find(o.key);
    if (it == groups.end() || cap == capacity.end() || cap->second != o.bytes) continue;
    const auto& planned = *it->second;
    if (o.expert_first != planned.expert_first || o.expert_count != planned.expert_count || o.bytes != planned.bytes ||
        o.owner.kind != planned.owner.kind || o.owner.index != planned.owner.index || o.part != planned.part)
      continue;
    if (o.id < 0 || size_t(o.id) >= trial.keep.size()) return 0;
    if (trial.keep[size_t(o.id)] == plan::Keep::resident) continue;
    if (packed_pool) {
      const uint64_t aligned = (o.bytes + 255ull) & ~255ull;
      const uint64_t next_pool = pool_bytes + aligned;
      const uint64_t next_held = ((next_pool + gran - 1) / gran) * gran;
      if (next_held > pool_room) continue;
      pool_bytes = next_pool;
    } else {
      const uint64_t need = ((o.bytes + gran - 1) / gran) * gran;
      if (need > pool_room - standalone_held) continue;
      standalone_held += need;
    }
    trial.keep[size_t(o.id)] = plan::Keep::resident;
    trial.ownership[size_t(o.id)] = plan::OwnershipPolicy::single_copy;
    ++placed;
  }
  if (!placed) return 0;
  const auto w = plan::walk(reservation, trial, options);
  if (!w.valid || w.held_peak_bytes > device_room) return 0;
  placement = std::move(trial);
  return placed;
}

}  // namespace flyx::exec
