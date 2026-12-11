// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/exec/plan_allocator.h"

#include <algorithm>

namespace flyx::exec {
namespace {

uint64_t mix64(uint64_t h, uint64_t v) {
  h ^= v;
  h *= 1099511628211ull;
  return h;
}

uint64_t key_of(const interfaces::ResourceObject& o) {
  return o.key ? o.key : interfaces::scoped_object_key(o.kind, o.owner, o.part, o.scope, o.session_id);
}

}  // namespace

size_t PlanAllocator::CompileKeyHash::operator()(const CompileKey& k) const noexcept {
  uint64_t h = 14695981039346656037ull;
  h = mix64(h, reinterpret_cast<uintptr_t>(k.bm));
  h = mix64(h, k.layout_hash);
  h = mix64(h, uint64_t(k.phase));
  h = mix64(h, uint64_t(k.kv_indexed ? 1 : 0));
  h = mix64(h, uint64_t(k.rows));
  h = mix64(h, uint64_t(k.pass_rows));
  h = mix64(h, uint64_t(k.sub_rows));
  h = mix64(h, uint64_t(k.order));
  h = mix64(h, uint64_t(k.pos_begin));
  h = mix64(h, uint64_t(k.context));
  h = mix64(h, k.session_id);
  h = mix64(h, uint64_t(k.active_classes_mask));
  h = mix64(h, k.host_tiers_version);
  return size_t(h);
}

void PlanAllocator::clear() {
  cache_.clear();
  active_bm_ = nullptr;
  active_phase_ = -1;
  active_kv_indexed_ = false;
  active_layout_hash_ = 0;
  active_rows_ = 0;
  active_pos_begin_ = -1;
  active_pos_invariant_ = false;
  active_session_id_ = 0;
  active_layers_.clear();
  active_resident_keys_.clear();
  last_decode_resident_keys_.clear();
  session_pinned_keys_.clear();
  other_phase_off_gpu_keys_.clear();
  has_fixed_host_tiers_ = false;
  host_pageable_keys_.clear();
  host_tiers_version_ = 0;
}

void PlanAllocator::seed_session_keys(const std::unordered_set<uint64_t>& pinned_keys,
                                      const std::unordered_set<uint64_t>& other_phase_off_gpu_keys) {
  for (uint64_t k : pinned_keys) session_pinned_keys_.insert(k);
  for (uint64_t k : other_phase_off_gpu_keys) other_phase_off_gpu_keys_.insert(k);
}

void PlanAllocator::seed_host_pageable_keys(const std::unordered_set<uint64_t>& pageable_keys) {
  has_fixed_host_tiers_ = true;
  host_pageable_keys_ = pageable_keys;
  ++host_tiers_version_;
}

PreparedExecution PlanAllocator::prepare(const AllocateRequest& req) {
  PreparedExecution out;
  if (!req.plan || !req.plan->ok) {
    out.error = req.plan && !req.plan->error.empty() ? req.plan->error : "PlanAllocator::prepare: invalid UnifiedPlan";
    return out;
  }
  const plan::UnifiedPlan& p = *req.plan;
  out.phase = p.phase;
  out.layout_hash = p.layout_hash;
  out.shape = p.shape;
  out.layers = p.layers;

  // Backend without set_resource_plan: succeed as a logical no-op so non-paged paths keep functioning cleanly.
  if (!req.api || !req.bmodel || !flyx_backend_has_resource_plan(req.api)) {
    out.ok = true;
    out.already_active = true;
    return out;
  }

  const int pass_rows = (p.shape.pass_rows > 0 && p.shape.pass_rows < p.shape.rows) ? p.shape.pass_rows : p.shape.rows;
  const int sub_rows = (p.shape.order == interfaces::ManifestOrder::layer_by_layer && p.shape.sub_rows > 0 &&
                        p.shape.sub_rows < pass_rows)
                           ? p.shape.sub_rows
                           : 0;
  const int64_t pos0 = std::max<int64_t>(req.work.pos_begin, 0);
  const int64_t ctx = std::max<int64_t>(req.work.max_ctx, pos0 + std::max(req.work.rows, 1));

  // Fast path: steady decode rounds 2..N (or identical active pass) -> 0 compile, 0 moves, 0 VMM!
  if (!req.seed_only && active_bm_ == req.bmodel && active_phase_ == p.phase &&
      active_layout_hash_ == p.layout_hash && active_session_id_ == req.work.session_id &&
      (p.phase == 1 || (active_rows_ == pass_rows && (active_pos_invariant_ || active_pos_begin_ == pos0)))) {
    ++fast_path_skips_;
    out.ok = true;
    out.cache_hit = true;
    out.already_active = true;
    return out;
  }

  CompileKey ckey;
  ckey.bm = req.bmodel;
  ckey.layout_hash = p.layout_hash;
  ckey.phase = p.phase;
  ckey.kv_indexed = (p.phase == 1) && p.kv_indexed;
  ckey.rows = p.phase == 1 ? 1 : pass_rows;
  ckey.pass_rows = ckey.rows;
  ckey.sub_rows = p.phase == 1 ? 0 : sub_rows;
  ckey.order = p.phase == 1 ? int(interfaces::ManifestOrder::pass_by_pass) : int(p.shape.order);
  ckey.pos_begin = p.phase == 1 ? 0 : pos0;
  ckey.context = ctx;
  ckey.session_id = req.work.session_id;
  ckey.active_classes_mask = req.active_classes_mask;
  ckey.host_tiers_version = host_tiers_version_;

  // Also check position-invariant entry (pos_begin == 0) for wide passes whose KV is resident.
  auto it = cache_.find(ckey);
  if (it == cache_.end() && ckey.pos_begin != 0) {
    CompileKey inv_key = ckey;
    inv_key.pos_begin = 0;
    auto inv_it = cache_.find(inv_key);
    if (inv_it != cache_.end() && inv_it->second.pos_invariant) {
      it = inv_it;
    }
  }

  CompiledEntry* entry = nullptr;
  if (it != cache_.end()) {
    ++compile_hits_;
    out.cache_hit = true;
    entry = &it->second;
  } else {
    ++compile_misses_;
    if (!req.build_manifest) {
      out.error = "PlanAllocator::prepare: missing build_manifest callback";
      return out;
    }

    interfaces::ManifestRequest mr;
    if (req.bound_model && req.bound_model->valid()) {
      mr = req.bound_model->make_request(ckey.rows, p.phase == 1,
                                         static_cast<interfaces::ManifestOrder>(ckey.order), ckey.sub_rows,
                                         ckey.pass_rows);
      mr.pos_begin = ckey.pos_begin;
      mr.context = ctx;
      mr.kv_indexed = ckey.kv_indexed;
    } else {
      mr.phase = p.phase == 1 ? interfaces::ManifestPhase::decode : interfaces::ManifestPhase::prefill;
      mr.order = static_cast<interfaces::ManifestOrder>(ckey.order);
      mr.rows = ckey.rows;
      mr.pass_rows = ckey.pass_rows;
      mr.sub_rows = ckey.sub_rows;
      mr.pos_begin = ckey.pos_begin;
      mr.context = ctx;
      mr.session_id = req.work.session_id;
      mr.round_rows = p.phase == 1 ? std::max(1, 1 + req.work.round_width) : 1;
      mr.speculation = req.work.speculation;
      mr.kv_fp8 = req.work.kv_fp8;
      mr.kv_draft = req.work.kv_draft;
      mr.kv_indexed = ckey.kv_indexed;
      mr.expert_group = req.work.expert_group_size > 0 ? req.work.expert_group_size : 8;
    }

    auto manifest_req_matches = [](const interfaces::ManifestRequest& a, const interfaces::ManifestRequest& b) {
      return a.phase == b.phase && a.order == b.order && a.rows == b.rows && a.pass_rows == b.pass_rows &&
             a.sub_rows == b.sub_rows && a.pos_begin == b.pos_begin && a.context == b.context &&
             a.session_id == b.session_id && a.round_rows == b.round_rows && a.speculation == b.speculation &&
             a.kv_fp8 == b.kv_fp8 && a.kv_draft == b.kv_draft && a.kv_indexed == b.kv_indexed &&
             a.expert_group == b.expert_group;
    };
    const bool reuse_manifest = p.manifest && manifest_req_matches(mr, p.manifest_req);
    interfaces::ResourceManifest built_manifest;
    const interfaces::ResourceManifest& manifest =
        reuse_manifest ? *p.manifest : (built_manifest = req.build_manifest(mr));
    if (manifest.objects.empty()) {
      out.ok = true;
      out.already_active = true;
      return out;
    }

    // Build WalkPlan aligned to this manifest's object ids using the UnifiedPlan's keep/host_tier/ownership decisions.
    plan::WalkPlan wp = plan::floor_plan(manifest);
    if (p.walk_plan.keep.size() == manifest.objects.size()) {
      wp = p.walk_plan;
    } else {
      // Cross-chunk manifest (e.g., pass_rows < total prompt rows): project placement by stable object key.
      wp.pull_ahead = p.walk_plan.pull_ahead;
      wp.stage_ahead = p.walk_plan.stage_ahead;
      wp.host_pageable.assign(manifest.objects.size(), 0);
      wp.compute_target.assign(manifest.objects.size(), FLYX_RES_COMPUTE_GPU);
      wp.ownership.assign(manifest.objects.size(), plan::OwnershipPolicy::keep_host_for_streaming);
      for (const auto& o : manifest.objects) {
        const uint64_t k = key_of(o);
        const size_t id = size_t(o.id);
        if (p.resident_keys.count(k)) {
          wp.keep[id] = plan::Keep::resident;
          wp.ownership[id] = plan::OwnershipPolicy::single_copy;
        } else if (p.host_read_keys.count(k)) {
          wp.keep[id] = plan::Keep::host_read;
          wp.ownership[id] = plan::OwnershipPolicy::single_copy;
          wp.compute_target[id] =
              p.host_compute_keys.count(k) ? FLYX_RES_COMPUTE_CPU : FLYX_RES_COMPUTE_GPU_HOST_READ;
        } else if (o.kind == interfaces::ObjectKind::kv_draft && !ckey.kv_indexed) {
          wp.keep[id] = plan::Keep::lent;
        } else if (o.kind == interfaces::ObjectKind::row_result || o.kind == interfaces::ObjectKind::staging ||
                   o.kind == interfaces::ObjectKind::feature_tap) {
          wp.keep[id] = (p.phase == 1) ? plan::Keep::lent : plan::Keep::streamed;
        } else if (o.kind == interfaces::ObjectKind::graph) {
          wp.keep[id] = plan::Keep::resident;
        } else {
          wp.keep[id] = plan::Keep::streamed;
        }
      }
    }
    const bool has_explicit_3tier = (wp.host_tier.size() == manifest.objects.size());
    if (!has_explicit_3tier) {
      // Preserve explicit pageable kv_exact decisions chosen by residency_solver (384K-1M prefill streams KV
      // write-backs through PageablePool at 0 pinned cost even though decode keeps kv_exact in session_pinned_keys_).
      std::vector<uint8_t> solver_pg_kv;
      if (p.phase == 0 && wp.host_pageable.size() == manifest.objects.size()) {
        solver_pg_kv.assign(manifest.objects.size(), 0);
        for (const auto& o : manifest.objects) {
          if (o.kind == interfaces::ObjectKind::kv_exact && wp.host_pageable[size_t(o.id)] != 0) {
            solver_pg_kv[size_t(o.id)] = 1;
          }
        }
      }
      plan::apply_pinned_object_keys(manifest, session_pinned_keys_, &wp);
      if (!solver_pg_kv.empty()) {
        for (size_t id = 0; id < manifest.objects.size(); ++id) {
          if (solver_pg_kv[id]) wp.host_pageable[id] = 1;
        }
      }
      if (has_fixed_host_tiers_) {
        // Preserve any pageable kv_exact decisions already chosen by the prefill solver while applying live weight
        // host tiers for streamed weights so prefill never emits weight tier mismatches.
        if (wp.host_pageable.size() != manifest.objects.size()) wp.host_pageable.assign(manifest.objects.size(), 0);
        bool any_streamed_pageable = false;
        for (const auto& o : manifest.objects) {
          const size_t id = size_t(o.id);
          const uint64_t k = key_of(o);
          if (o.kind == interfaces::ObjectKind::kv_exact) {
            if (id < wp.keep.size() && wp.keep[id] == plan::Keep::streamed && wp.host_pageable[id] != 0) {
              any_streamed_pageable = true;
            }
            continue;
          }
          wp.host_pageable[id] = 0;
          if (id < wp.keep.size() && wp.keep[id] != plan::Keep::host_read && host_pageable_keys_.count(k) != 0) {
            wp.host_pageable[id] = 1;
            if (wp.keep[id] == plan::Keep::streamed) any_streamed_pageable = true;
          }
        }
        if (any_streamed_pageable) {
          wp.stage_ahead = std::max(wp.stage_ahead, 2);
        } else {
          wp.stage_ahead = 0;
        }
      }
    }
    if (p.phase == 0 && wp.ownership.size() != manifest.objects.size() && !other_phase_off_gpu_keys_.empty()) {
      wp.moves_off_device_in_other_phase.assign(manifest.objects.size(), 0);
      for (const auto& o : manifest.objects) {
        if (other_phase_off_gpu_keys_.count(key_of(o)) != 0) {
          wp.moves_off_device_in_other_phase[size_t(o.id)] = 1;
        }
      }
    }

    plan::WalkOptions wopt;
    wopt.vmm = req.vmm_cost;
    wopt.held_granule_bytes =
        (req.vmm_cost && req.vmm_cost->granule_bytes > 0) ? req.vmm_cost->granule_bytes : req.held_granule_bytes;
    wopt.stream_arena_kind_mask = req.active_classes_mask;
    wopt.include_workspace_in_arena = (p.phase == 0);
    wopt.include_lent_in_arena = (p.phase == 0) && req.include_lent_in_arena;
    wopt.exclude_decode_lent_rows = (p.phase == 1);
    wopt.pack_resident_weights_in_pool = true;

    const bool reuse_walk =
        reuse_manifest && p.walk_result.valid && p.walk_arena_mask == wopt.stream_arena_kind_mask &&
        p.walk_include_lent == wopt.include_lent_in_arena && p.walk_granule_bytes == wopt.held_granule_bytes &&
        wp.pull_ahead == p.walk_plan.pull_ahead && wp.stage_ahead == p.walk_plan.stage_ahead &&
        wp.keep == p.walk_plan.keep && wp.hold_between_uses == p.walk_plan.hold_between_uses &&
        wp.host_pageable == p.walk_plan.host_pageable && wp.host_tier == p.walk_plan.host_tier &&
        wp.ownership == p.walk_plan.ownership && wp.compute_target == p.walk_plan.compute_target &&
        wp.moves_off_device_in_other_phase == p.walk_plan.moves_off_device_in_other_phase;
    plan::WalkResult computed_wr;
    const plan::WalkResult& wr = reuse_walk ? p.walk_result : (computed_wr = plan::walk(manifest, wp, wopt));
    if (!wr.valid) {
      out.error = std::string("PlanAllocator::prepare walk failed: ") + (wr.error ? wr.error : "invalid walk");
      return out;
    }

    plan::StreamArenaOptions arena_opt;
    arena_opt.object_kind_mask = req.active_classes_mask;
    arena_opt.include_workspace = (p.phase == 0);
    arena_opt.include_lent = (p.phase == 0) && req.include_lent_in_arena;
    arena_opt.compute_legacy_vmm = false;
    const plan::StreamArenaPlan arena_plan = plan::plan_stream_arena(manifest, wp, wr, arena_opt);
    std::string arena_why;
    if (!arena_plan.valid || !plan::validate_stream_arena(manifest, wp, wr, arena_plan, &arena_why)) {
      out.error = std::string("PlanAllocator::prepare stream arena failed: ") +
                  (!arena_plan.valid ? (arena_plan.error.empty() ? "invalid arena" : arena_plan.error) : arena_why);
      return out;
    }

    CompiledEntry compiled;
    compiled.flat = plan::flatten_resource_plan(manifest, wr, mr, 0, nullptr, &wp, &arena_plan);
    compiled.pos_invariant = true;
    for (const auto& o : manifest.objects) {
      const size_t id = size_t(o.id);
      if (id < wp.keep.size() && wp.keep[id] == plan::Keep::host_read) {
        const bool is_explicit_pg =
            (id < wp.host_tier.size() && wp.host_tier[id] == int8_t(FLYX_RES_HOST_PAGEABLE)) ||
            (id < wp.host_pageable.size() && wp.host_pageable[id] != 0);
        if (is_explicit_pg) compiled.pageable_host_keys.push_back(key_of(o));
        else compiled.host_read_keys.push_back(key_of(o));
      }
      if ((o.kind == interfaces::ObjectKind::kv_exact || o.kind == interfaces::ObjectKind::kv_draft ||
           o.kind == interfaces::ObjectKind::recurrent_state) &&
          o.bytes > 0 && id < wp.keep.size() && wp.keep[id] != plan::Keep::resident) {
        compiled.pos_invariant = false;
      }
    }

    // Cap cache size to keep memory bounded across arbitrary prompt lengths.
    if (cache_.size() >= 64) cache_.clear();
    auto [inserted, _] = cache_.emplace(ckey, std::move(compiled));
    entry = &inserted->second;
  }

  // Publish delta residency to backend (ABI 107 phase=4 when seed_only, else compiled flat plan).
  uint32_t out_mask = req.active_classes_mask;
  flyx_resource_plan cplan = *entry->flat.c_plan();
  cplan.out_active_classes_mask = &out_mask;
  if (req.seed_only) cplan.phase = 4u;

  if (req.api->set_resource_plan(req.bmodel, &cplan) != 0) {
    const char* berr = req.api->last_error ? req.api->last_error() : "set_resource_plan failed";
    out.error = std::string("PlanAllocator::prepare set_resource_plan failed: ") + (berr ? berr : "unknown error");
    return out;
  }

  if (!req.seed_only) {
    for (uint64_t k : entry->host_read_keys) {
      session_pinned_keys_.insert(k);
      if (has_fixed_host_tiers_ && host_pageable_keys_.erase(k) > 0) {
        ++host_tiers_version_;
      }
    }
    for (uint64_t k : entry->pageable_host_keys) {
      session_pinned_keys_.erase(k);
      if (has_fixed_host_tiers_ && host_pageable_keys_.insert(k).second) {
        ++host_tiers_version_;
      }
    }
  }
  out.host_read_keys = entry->host_read_keys;
  out.out_active_classes_mask = out_mask;

  if (req.seed_only || p.phase == 1) {
    last_decode_resident_keys_ = p.resident_keys;
  }
  if (!req.seed_only) {
    active_bm_ = req.bmodel;
    active_phase_ = p.phase;
    active_kv_indexed_ = (p.phase == 1) ? p.kv_indexed : active_kv_indexed_;
    active_layout_hash_ = p.layout_hash;
    active_rows_ = ckey.rows;
    active_pos_begin_ = ckey.pos_begin;
    active_pos_invariant_ = entry->pos_invariant;
    active_session_id_ = req.work.session_id;
    active_layers_ = p.layers;
    active_resident_keys_ = p.resident_keys;
  }

  out.ok = true;
  return out;
}

}  // namespace flyx::exec
