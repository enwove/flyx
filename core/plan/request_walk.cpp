// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/plan/request_walk.h"

#include <algorithm>

namespace flyx::plan {

using interfaces::ManifestOrder;
using interfaces::ManifestPhase;
using interfaces::ManifestRequest;

const std::shared_ptr<const interfaces::SessionKvGeometry>& request_kv_geometry(const PlanRequest& req) {
  static const std::shared_ptr<const interfaces::SessionKvGeometry> kNone;
  return req.bound_model ? req.bound_model->session.kv_geometry : kNone;
}

ManifestRequest make_manifest_request(const PlanRequest& req, int rows, bool is_decode, ManifestOrder order,
                                      int sub_rows, int pass_rows, int64_t ctx_override, bool kv_indexed) {
  ManifestRequest mr;
  if (req.bound_model && req.bound_model->valid()) {
    mr = req.bound_model->make_request(rows, is_decode, order, sub_rows, pass_rows);
  } else {
    mr.phase = is_decode ? ManifestPhase::decode : ManifestPhase::prefill;
    mr.order = order;
    mr.rows = std::max(rows, 1);
    mr.pass_rows = pass_rows > 0 ? pass_rows : mr.rows;
    mr.sub_rows = sub_rows;
    mr.pos_begin = std::max<int64_t>(req.work.pos_begin, 0);
    mr.context = std::max<int64_t>(req.work.max_ctx, mr.pos_begin + mr.rows);
    mr.session_id = req.work.session_id;
    mr.round_rows = is_decode ? std::max(rows, 1) : 1;
    mr.speculation = req.work.speculation;
    mr.kv_format = req.work.kv_format;
    mr.kv_draft = req.work.kv_draft;
    mr.expert_group = req.work.expert_group_size > 0 ? req.work.expert_group_size : 8;
    // A binding without a model tree is still the session's: its caches are sized on its geometry.
    if (req.bound_model) mr.kv_geometry = req.bound_model->session.kv_geometry;
  }
  mr.kv_indexed = is_decode ? kv_indexed : false;
  if (ctx_override > 0) mr.context = std::max<int64_t>(mr.context, ctx_override);
  return mr;
}

ManifestRequest decode_request(const PlanRequest& req, int width, int64_t capacity, int64_t bucket, bool indexed) {
  auto mr = make_manifest_request(req, width, true, ManifestOrder::pass_by_pass, 0, width, capacity, indexed);
  mr.pos_begin = bucket < capacity ? std::max<int64_t>(bucket - width, 1) : std::max<int64_t>(capacity - width, 0);
  return mr;
}

uint64_t held_granule_of(const RuntimeStateSnapshot& st) {
  return (st.vmm_cost && st.vmm_cost->granule_bytes > 0) ? st.vmm_cost->granule_bytes : st.held_granule_bytes;
}

PassWalkContract walk_contract_of(const RuntimeStateSnapshot& st, int phase, uint64_t carried_prefill_bytes) {
  PassWalkContract c;
  c.phase = phase;
  c.active_classes_mask = st.active_classes_mask;
  c.vmm = st.vmm_cost;
  c.held_granule_bytes = st.held_granule_bytes;
  c.include_lent_in_arena = st.include_lent_in_arena;
  c.carried_prefill_bytes = carried_prefill_bytes;
  c.stage_ring_floor_bytes = st.stage_ring_floor_bytes;
  return c;
}

WalkOptions state_walk_options(const RuntimeStateSnapshot& st, int phase, uint64_t carried_prefill_bytes) {
  return pass_walk_options(walk_contract_of(st, phase, carried_prefill_bytes));
}

void stamp_walk_contract(UnifiedPlan* out, const WalkOptions& wopt, uint64_t carried_prefill_bytes) {
  out->walk_arena_mask = wopt.stream_arena_kind_mask;
  out->walk_include_lent = wopt.include_lent_in_arena;
  out->walk_granule_bytes = wopt.held_granule_bytes;
  out->walk_carried_prefill_bytes = carried_prefill_bytes;
}

WalkSource bind_source_of(const UnifiedPlan& p, const HandPlanShape& shape, uint32_t active_classes_mask) {
  WalkSource s;
  s.phase = p.phase;
  s.walk_plan = &p.walk_plan;
  s.manifest = p.manifest.get();
  s.layout_hash = p.layout_hash;
  s.shape = shape;
  s.hashed_classes_mask = active_classes_mask;
  s.kv_indexed = p.kv_indexed;
  s.resident_keys = &p.resident_keys;
  s.host_read_keys = &p.host_read_keys;
  s.host_compute_keys = &p.host_compute_keys;
  s.off_gpu_keys = &p.off_gpu_keys;
  s.hand_plan = p.manual_origin ? &p.hand_plan : nullptr;
  return s;
}

HostTierFacts host_tier_facts_of(const RuntimeStateSnapshot& st) {
  HostTierFacts f;
  f.session_pinned_keys = &st.session_pinned_keys;
  f.other_phase_off_gpu_keys = &st.other_phase_off_gpu_keys;
  f.fixed = st.host_tiers_fixed;
  f.fixed_pageable_keys = &st.fixed_host_pageable_keys;
  return f;
}

}  // namespace flyx::plan
