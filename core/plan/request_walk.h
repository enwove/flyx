// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// What a planner request says to the two things every solve asks: the manifest builder and the walk.
#pragma once

#include <cstdint>
#include <memory>
#include <utility>

#include "core/interfaces/resource_manifest.h"
#include "core/plan/manifest_objects.h"
#include "core/plan/pool_layout.h"
#include "core/plan/resource_walk.h"
#include "core/plan/unified_planner.h"
#include "core/plan/walk_index.h"
#include "core/plan/walk_projection.h"

namespace flyx::plan {

// The geometry every manifest of `req` is sized on (make_manifest_request's): the bound session's, else none.
const std::shared_ptr<const interfaces::SessionKvGeometry>& request_kv_geometry(const PlanRequest& req);

interfaces::ManifestRequest make_manifest_request(const PlanRequest& req, int rows, bool is_decode,
                                                  interfaces::ManifestOrder order, int sub_rows, int pass_rows,
                                                  int64_t ctx_override = 0, bool kv_indexed = false);
// A decode round of `width` rows in a session of `capacity` positions, at the end of the K/V bucket `bucket`.
interfaces::ManifestRequest decode_request(const PlanRequest& req, int width, int64_t capacity, int64_t bucket,
                                           bool indexed);

// The walk's held granule for this state (the solver's ResidencySolverInput::held_granule_bytes too).
uint64_t held_granule_of(const RuntimeStateSnapshot& st);

PassWalkContract walk_contract_of(const RuntimeStateSnapshot& st, int phase, uint64_t carried_prefill_bytes = 0);
WalkOptions state_walk_options(const RuntimeStateSnapshot& st, int phase, uint64_t carried_prefill_bytes = 0);
void stamp_walk_contract(UnifiedPlan* out, const WalkOptions& wopt, uint64_t carried_prefill_bytes);
// A plan's decisions as every bind of it reads them, and so every quote: its manifest's ids when it carries one, else
// its layout hash over `shape` (the pass asked for), a manual plan's rules or its key sets; a manual plan's rules also
// with a manifest, where they leave its residents' moves_off open to completion by key (walk_projection.h).  Manual is
// the plan's explicit origin (manual_origin, set only by the hand-plan entry), never inferred from its hand_plan
// content: an automatic winner's exported hand_plan is a serialization, and an all-default manual plan is still manual.
WalkSource bind_source_of(const UnifiedPlan& p, const HandPlanShape& shape, uint32_t active_classes_mask);
// Where the host copies of this state's weights are.  Refers to `st`.
HostTierFacts host_tier_facts_of(const RuntimeStateSnapshot& st);

// Gives the residents `should_keep` names a host copy (keep_host_for_streaming) where `accept_walk` takes the walk with
// them: *wp and *wr_out are then that plan and its walk.  All or none.
template <class ShouldKeepFn, class AcceptWalkFn>
bool try_keep_resident_host_mirrors(const interfaces::ResourceManifest& m, const WalkIndex& index,
                                    const WalkOptions& wopt, const RuntimeStateSnapshot& st, bool reset_moves_off,
                                    bool set_host_tiers, ShouldKeepFn&& should_keep, AcceptWalkFn&& accept_walk,
                                    WalkPlan* wp, WalkResult* wr_out) {
  const size_t N = m.objects.size();
  WalkPlan trial = *wp;
  if (reset_moves_off || trial.moves_off_device_in_other_phase.size() != N) {
    trial.moves_off_device_in_other_phase.assign(N, 0);
  }
  bool any = false;
  for (const interfaces::ResourceObject& o : m.objects) {
    const size_t id = size_t(o.id);
    if (!is_weight_object_kind(o.kind) || trial.keep[id] != Keep::resident) continue;
    const uint64_t k = object_key_of(o);
    if (!should_keep(o, id, k, trial)) continue;
    trial.ownership[id] = OwnershipPolicy::keep_host_for_streaming;
    trial.moves_off_device_in_other_phase[id] = 1;
    if (set_host_tiers) {
      const bool is_pg = st.pageable_weight(k);
      trial.host_pageable[id] = is_pg ? 1 : 0;
      trial.host_tier[id] = is_pg ? int8_t(FLYX_RES_HOST_PAGEABLE) : int8_t(FLYX_RES_HOST_PINNED);
    }
    any = true;
  }
  if (!any) return false;
  WalkResult wr = walk(index, trial, wopt);
  if (!accept_walk(wr)) return false;
  *wp = std::move(trial);
  *wr_out = std::move(wr);
  return true;
}

}  // namespace flyx::plan
