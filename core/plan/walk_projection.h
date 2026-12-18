// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// One pass's walk plan from a solved plan's decisions, and the walk options every pass is walked and packed with.
// Pure functions of their inputs (no allocator, backend or clock): PlanAllocator binds exactly what
// project_pass_walk_plan returns, so a planner that calls it prices the walk the allocator will bind.
//
// Where a pass's per-object decisions come from (ProjectionSource):
//   own         the source manifest lists the target's stable keys in the target's order, or (no source manifest)
//               the plan's own layout hash reproduces on the target: ids carry over unchanged.
//   by_key      the source manifest lists other keys, more or fewer, or the same keys in another order: every decision
//               (keep, CPU target, host tier, ownership, moves_off, hold, host_pageable, file backing) follows its
//               object's stable key. Never by position, never by count.
//   hand_rules  no source manifest, a manual plan: its rules, applied to the target manifest.
//   key_sets    no source manifest otherwise (a stay-at-home plan, or a plan whose ids cannot be proven): placements
//               from the plan's key sets; per-id decisions are adopted only when every id's placement agrees with them.
// A target object no source decision names is `missing`: it takes the rule for its kind (graph resident; row results,
// taps and staging lent in a decode round, streamed in a prefill pass; a non-indexed draft K/V lent; anything else
// streamed), the rules the planner's stay-at-home and decode layouts place them by. A source
// object the target lacks is `dropped`. Depth (pull_ahead, stage_ahead) is the source's. Holds are per object: a
// one-pass walk ends every hold at the pass (the fence), so only the part of a hold outside the pass is cut.
//
// The session's host-tier facts then apply to every object whose host tier the plan left open (no host_tier entry,
// or FLYX_RES_HOST_UNSPECIFIED): objects another phase reads in place stay pinned, except a prefill pass's K/V the
// plan placed pageable; with tiers fixed at load, host copies are where they were loaded (a host_read is pinned).
// When that changed a tier and nothing streamed stays pageable, stage_ahead becomes 0 (nothing to stage); otherwise
// the plan's own depth stands (never a constant). In a prefill pass, a resident another phase moves off the device
// keeps its host copy (moves_off_device_in_other_phase set, by key) where the plan made no such decision: a plan with
// neither ownership nor moves_off decisions, or a manual plan's resident that is not single_copy (a single_copy
// resident moves its only copy, and the walk charges it nothing). A bit the plan set is never cleared; a solve's
// mask, or a solve's ownership without one, is its own pricing and is never completed here.
#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <unordered_set>
#include <vector>

#include "core/interfaces/resource_manifest.h"
#include "core/plan/hand_plan.h"
#include "core/plan/resource_walk.h"

namespace flyx::plan {

// The walk-option contract of one bound pass: what plan::walk is given for a pass of `phase` that is packed into the
// shared phase pool. Planner walks that a binding may reuse must be walked under the same contract.
struct PassWalkContract {
  int phase = 0;  // 0 = prefill pass, 1 = decode round
  uint32_t active_classes_mask = ~0u;
  std::optional<VmmCostModel> vmm;
  uint64_t held_granule_bytes = 2ull << 20;  // the granule when `vmm` names none
  bool include_lent_in_arena = true;         // prefill passes only (a decode round never packs lent rows)
  uint64_t carried_prefill_bytes = 0;        // prefill passes only (reserved [0, carried) arena prefix)
};

uint64_t contract_granule_bytes(const PassWalkContract& c);
WalkOptions pass_walk_options(const PassWalkContract& c);

// Every decision field of the two walk plans is equal (the walk and the flat plan of one would be the other's).
bool same_walk_plan(const WalkPlan& a, const WalkPlan& b);

// The name of a bound pass layout: compute_plan_layout_hash, with the walk-plan decisions it does not cover
// (moves_off_device_in_other_phase, host_file_backed: both move the walk's host peaks) mixed in when any is set, so
// two layouts whose walks differ never share a name. Equal to compute_plan_layout_hash when none is set.
uint64_t pass_layout_hash(const interfaces::ResourceManifest& m, const WalkPlan& wp, const HandPlanShape& shape,
                          int phase, uint32_t active_classes_mask, bool kv_indexed);

// A solved plan's decisions: by object id of `manifest` (when known) and by stable key.
struct WalkSource {
  int phase = 0;
  const WalkPlan* walk_plan = nullptr;                     // required
  const interfaces::ResourceManifest* manifest = nullptr;  // the manifest walk_plan's ids index (nullptr: unknown)
  // Without a manifest, what the plan's layout hash was computed over (compute_plan_layout_hash's other inputs).
  uint64_t layout_hash = 0;
  HandPlanShape shape;
  uint32_t hashed_classes_mask = ~0u;
  bool kv_indexed = false;
  // The plan's placements by stable key (UnifiedPlan's key sets); nullptr: empty.
  const std::unordered_set<uint64_t>* resident_keys = nullptr;
  const std::unordered_set<uint64_t>* host_read_keys = nullptr;
  const std::unordered_set<uint64_t>* host_compute_keys = nullptr;
  const std::unordered_set<uint64_t>* off_gpu_keys = nullptr;
  // A manual plan's rules (nullptr: not a manual plan; a solve's reconstructed HandPlan is not one). Placements use
  // them only without a source manifest; with one, they mark the plan's moves_off as open to completion by key.
  const HandPlan* hand_plan = nullptr;
};

// The session's host-tier facts a pass binds against (allocator-owned compile inputs); nullptr sets are empty.
struct HostTierFacts {
  const std::unordered_set<uint64_t>* session_pinned_keys = nullptr;       // read in place by another phase
  const std::unordered_set<uint64_t>* other_phase_off_gpu_keys = nullptr;  // moved off the device by another phase
  bool fixed = false;                                                      // host tiers fixed at load
  const std::unordered_set<uint64_t>* fixed_pageable_keys = nullptr;       // ... these in pageable RAM
};

enum class ProjectionSource : uint8_t { own, by_key, hand_rules, key_sets };

struct PassProjection {
  bool ok = false;
  std::string error;
  ProjectionSource source = ProjectionSource::own;
  WalkPlan wp;
  bool same_as_source = false;  // own, and wp equals the source walk plan field for field
  bool retiered = false;        // the host-tier facts changed a host tier, stage_ahead or moves_off decision
  bool per_id_adopted = false;  // per-id decisions (hold, tiers, ownership, moves_off) came from the source arrays
  int missing = 0;              // target objects no source decision names (floor rule for their kind)
  int dropped = 0;              // source objects the target lacks
};

// The walk plan of one pass over `target` (whose ids index the result) from `src`'s decisions, completed with the
// session's host-tier facts. `target_kv_indexed`: the pass's manifest request runs indexed attention. Refuses (ok
// false, error) a source manifest whose ids are not positions or whose keys repeat, a target whose keys repeat, a
// source array sized for neither manifest, and a manual plan whose rules do not apply to the target.
PassProjection project_pass_walk_plan(const WalkSource& src, const interfaces::ResourceManifest& target,
                                      bool target_kv_indexed, const HostTierFacts& facts);

// What project_pass_walk_plan reads of the two manifests alone, kept to project many walk plans between the same pair
// (a pricing's candidates onto its passes) without re-keying them: the target's keys (its refusal when its ids are
// not positions or its keys repeat), whether the source lists the same keys and ids in order, and otherwise each
// target object's source id by stable key (the source's refusal when its ids are not positions or its keys repeat).
struct ProjectionIndexMap {
  const interfaces::ResourceManifest* source = nullptr;  // nullptr: projections without a source manifest
  const interfaces::ResourceManifest* target = nullptr;
  std::string target_error;
  std::string source_error;
  std::vector<uint64_t> target_keys;
  bool same_keys = false;  // the source's ids and keys are the target's, in order (`from` stays empty)
  std::vector<int> from;   // target id -> source id with that key, -1 where the source has none
  bool identity = false;   // every target id maps to itself and the source has no other object
  int matched = 0;         // target objects found in the source
};
ProjectionIndexMap build_projection_index_map(const interfaces::ResourceManifest* source,
                                              const interfaces::ResourceManifest& target);

// project_pass_walk_plan through a map built for (src.manifest, target): the same projection, refusals included,
// without rebuilding the map.  Refuses a map built for other manifests.
PassProjection project_by_index_map(const WalkSource& src, const interfaces::ResourceManifest& target,
                                    const ProjectionIndexMap& map, bool target_kv_indexed,
                                    const HostTierFacts& facts);

}  // namespace flyx::plan
