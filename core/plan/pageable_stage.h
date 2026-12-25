// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// A decode plan's pageable expert stage, priced once (core/interfaces/pageable_stage.h has the formula and why).
//
// The stage is the model's, outside the paged pool the walk sizes (held_peak_bytes), so the walk leaves it out and
// the plan states it beside the walk: WalkResult::pageable_stage_bytes, set by the planner that chose the placement
// (decode_pageable_stage_bytes over its walk plan) and read wherever a plan is admitted against device bytes
// (walk_device_need).  The backend holds the buffer only while a decode plan that needs it is bound, sizes it to the
// same count at that publish and reports it with the paged pool (flyx_memory_info::paged_device): every budget adds it
// back as the next publish's to place, so a plan, a re-plan or the next turn's plan charges it once, never on top of
// the buffer an earlier plan left.
//
// The rounds a plan's stage covers are the widest any lowered round plan may run (PageableStageRounds::round_rows,
// the engine's Plans::widest_round_rows, never below the plan's own round): a round that routes more pairs than the
// plan priced would grow the buffer past what the plan was admitted with.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <map>
#include <vector>

#include "core/interfaces/pageable_stage.h"
#include "core/interfaces/resource_manifest.h"
#include "core/plan/resource_walk.h"
#include "flyx/backend_abi.h"

namespace flyx::plan {

struct PageableStageRounds {
  int round_rows = 0;                  // rows of the widest round the plan's rounds may take (<= 0: none priced)
  std::map<int, int> top_k_by_layer;   // physical layer -> routed experts per row; missing or <= 0: unknown
  bool operator==(const PageableStageRounds&) const = default;
};

// Whether the walk plan leaves `id` off the device in pageable host RAM, as the published object states it
// (flatten_resource_plan's host_tier: the plan's tier where it has one, else its host_pageable flag): a decode round
// stages such a group to read it, whatever its compute target (the backend's bind takes every one of a layer to the
// stage. Other groups in the layer can still run on the CPU from pinned slabs).
inline bool pageable_host_read(const WalkPlan& wp, size_t id) {
  if (id >= wp.keep.size() || wp.keep[id] != Keep::host_read) return false;
  if (id < wp.host_tier.size()) return wp.host_tier[id] == int8_t(FLYX_RES_HOST_PAGEABLE);
  return id < wp.host_pageable.size() && wp.host_pageable[id] != 0;
}

// The chance that a call of `rows` rows, each routing to `top_k` of a layer's experts, routes a pair to a group taking
// `share` of the layer's pairs: rows x top_k independent draws, each the group's with that share.  The stage copies a
// pageable group once a call that hits it.  0 without rows; 1 where top_k is unknown (<= 0): priced as routed.
inline double group_touch_probability(double share, int top_k, int rows) {
  if (rows <= 0) return 0.0;
  if (top_k <= 0) return 1.0;
  return 1.0 - std::pow(1.0 - std::clamp(share, 0.0, 1.0), double(rows) * double(top_k));
}

// The stage a decode plan placing `m` by `wp` takes for rounds of `rounds`: the largest layer's bound over its
// pageable expert groups.  A layer whose top_k is unknown takes every pageable group it has (the most any round can
// touch); 0 when no round is priced or no expert group is pageable.
inline uint64_t decode_pageable_stage_bytes(const interfaces::ResourceManifest& m, const WalkPlan& wp,
                                            const PageableStageRounds& rounds) {
  if (rounds.round_rows <= 0) return 0;
  std::map<int, std::vector<uint64_t>> slabs_by_layer;
  for (const interfaces::ResourceObject& o : m.objects) {
    if (o.kind != interfaces::ObjectKind::expert_group || o.owner.kind != interfaces::OwnerKind::layer || o.bytes == 0)
      continue;
    if (o.id < 0 || !pageable_host_read(wp, size_t(o.id))) continue;
    slabs_by_layer[o.owner.index].push_back(o.bytes);
  }
  uint64_t most = 0;
  for (auto& [layer, slabs] : slabs_by_layer) {
    const auto it = rounds.top_k_by_layer.find(layer);
    const int top_k = it == rounds.top_k_by_layer.end() ? 0 : it->second;
    const int64_t pairs = top_k > 0 ? interfaces::pageable_stage::round_pairs(rounds.round_rows, top_k) : -1;
    most = std::max(most, interfaces::pageable_stage::bound(std::move(slabs), pairs));
  }
  return most;
}

// The device bytes a plan's walk is admitted with: the pool's held peak (or the arena or logical peak a walk without
// one states) and the decode stage beside it, saturating.
inline uint64_t walk_device_need(const WalkResult& w) {
  const uint64_t pool = walk_pool_need(w);
  return w.pageable_stage_bytes > UINT64_MAX - pool ? UINT64_MAX : pool + w.pageable_stage_bytes;
}

}  // namespace flyx::plan
