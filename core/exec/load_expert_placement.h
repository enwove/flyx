// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>
#include <unordered_map>
#include <utility>

#include "core/plan/unified_planner.h"

namespace flyx::exec {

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
    trial.keep[size_t(o.id)] = plan::Keep::resident;
    trial.ownership[size_t(o.id)] = plan::OwnershipPolicy::single_copy;
    ++placed;
  }
  if (!placed) return 0;
  // A load uses individual mappings before the shared pool exists. Reprice the projected
  // placement with those granules and the load's own workspace before committing any choice.
  const auto w = plan::walk(load, trial, options);
  if (!w.valid || w.held_peak_bytes > device_room) return 0;
  placement = std::move(trial);
  return placed;
}

}  // namespace flyx::exec
