// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/plan/walk_projection.h"

#include <algorithm>
#include <cstring>

#include <unordered_map>
#include <vector>

#include "core/plan/manifest_keys.h"
#include "core/plan/manifest_objects.h"
#include "core/plan/unified_planner.h"

namespace flyx::plan {
namespace {

using interfaces::ObjectKind;
using interfaces::ResourceManifest;
using interfaces::ResourceObject;

bool has(const KeySet* s, uint64_t k) { return s && s->count(k) != 0; }

// The plan left this object's host tier to the session (no explicit tier for it).
bool tier_open(const WalkPlan& wp, size_t id) {
  return id >= wp.host_tier.size() || wp.host_tier[id] == int8_t(FLYX_RES_HOST_UNSPECIFIED);
}

bool host_copy_pageable(const WalkPlan& wp, size_t id) {
  if (!tier_open(wp, id)) return wp.host_tier[id] == int8_t(FLYX_RES_HOST_PAGEABLE);
  return id < wp.host_pageable.size() && wp.host_pageable[id] != 0;
}

struct RulePlace {
  Keep keep = Keep::streamed;
  uint8_t compute = FLYX_RES_COMPUTE_GPU;
  bool decided = false;  // a key set or the object's kind decides it (otherwise: the floor, streamed)
};

// Placement by the plan's key sets, then by the floor rule for the object's kind.
RulePlace rule_place(const ResourceObject& o, uint64_t k, int phase, bool kv_indexed, const WalkSource& src) {
  if (has(src.resident_keys, k)) return {Keep::resident, FLYX_RES_COMPUTE_GPU, true};
  if (has(src.host_read_keys, k)) {
    return {Keep::host_read,
            uint8_t(has(src.host_compute_keys, k) ? FLYX_RES_COMPUTE_CPU : FLYX_RES_COMPUTE_GPU_HOST_READ), true};
  }
  switch (o.kind) {
    case ObjectKind::graph:
      return {Keep::resident, FLYX_RES_COMPUTE_GPU, true};  // exists only on the device
    case ObjectKind::kv_draft:
      if (!kv_indexed) return {Keep::lent, FLYX_RES_COMPUTE_GPU, true};
      break;
    case ObjectKind::kv_exact:
      if (always_resident(o.kind, o.owner.kind)) return {Keep::resident, FLYX_RES_COMPUTE_GPU, true};
      break;
    case ObjectKind::row_result:
    case ObjectKind::feature_tap:
    case ObjectKind::staging:  // as the planner's stay-at-home and decode layouts place them
      return {phase == 1 ? Keep::lent : Keep::streamed, FLYX_RES_COMPUTE_GPU, true};
    default:
      break;
  }
  return {Keep::streamed, FLYX_RES_COMPUTE_GPU, has(src.off_gpu_keys, k)};
}

OwnershipPolicy rule_ownership(const ResourceObject& o, Keep keep) {
  const bool device_only = o.kind == ObjectKind::graph || o.kind == ObjectKind::staging;
  const bool on_one_side = keep == Keep::resident || keep == Keep::host_read;
  return (!device_only && on_one_side) ? OwnershipPolicy::single_copy : OwnershipPolicy::keep_host_for_streaming;
}

// Every non-empty per-id array of `wp` has `n` entries (an empty one leaves its decision to the walk's default).
bool arrays_sized(const WalkPlan& wp, size_t n, const char** which) {
  auto ok = [&](size_t size, const char* name) {
    if (size == 0 || size == n) return true;
    *which = name;
    return false;
  };
  return ok(wp.hold_between_uses.size(), "hold_between_uses") && ok(wp.host_pageable.size(), "host_pageable") &&
         ok(wp.host_file_backed.size(), "host_file_backed") &&
         ok(wp.moves_off_device_in_other_phase.size(), "moves_off_device_in_other_phase") &&
         ok(wp.compute_target.size(), "compute_target") && ok(wp.ownership.size(), "ownership") &&
         ok(wp.host_tier.size(), "host_tier");
}

// dst[t] = src[from[t]] (fill where from[t] < 0); an empty source stays undecided (empty).
template <class T>
void carry(const std::vector<T>& src, const std::vector<int>& from, T fill, std::vector<T>* dst) {
  dst->clear();
  if (src.empty()) return;
  dst->assign(from.size(), fill);
  for (size_t t = 0; t < from.size(); ++t) {
    if (from[t] >= 0) (*dst)[t] = src[size_t(from[t])];
  }
}

// Decisions carried from a source manifest by stable key (identity: ids already line up), through `map`'s ids.
bool project_by_manifest(const WalkSource& src, const ResourceManifest& target, const ProjectionIndexMap& map,
                         bool kv_indexed, PassProjection* out) {
  const WalkPlan& sw = *src.walk_plan;
  const std::vector<uint64_t>& tkeys = map.target_keys;
  const size_t S = src.manifest->objects.size();
  const size_t N = target.objects.size();
  if (!map.source_error.empty()) {
    out->error = map.source_error;
    return false;
  }
  const char* bad = nullptr;
  if (!arrays_sized(sw, S, &bad) || (!sw.keep.empty() && sw.keep.size() != S)) {
    out->error = std::string("walk projection: the source walk plan's ") + (bad ? bad : "keep") +
                 " is not sized for its manifest (" + std::to_string(S) + " objects)";
    return false;
  }

  // The source lists the target's keys in its order: each object is its own source (map.from is left empty then).
  std::vector<int> same;
  if (map.same_keys) {
    same.resize(N);
    for (size_t t = 0; t < N; ++t) same[t] = int(t);
  }
  const std::vector<int>& from = map.same_keys ? same : map.from;
  out->source = map.identity ? ProjectionSource::own : ProjectionSource::by_key;
  out->dropped = int(S) - map.matched;
  out->per_id_adopted = true;

  // keep: the source's by key; where it has none (a cleared keep, or an object it lacks), the plan's key sets.
  const bool keep_decided = sw.keep.size() == S && S > 0;
  WalkPlan& wp = out->wp;
  wp.keep.assign(N, Keep::streamed);
  std::vector<uint8_t> rule_compute(N, FLYX_RES_COMPUTE_GPU);
  for (size_t t = 0; t < N; ++t) {
    // A carried keep reads no rule (and its rule_compute is read only where nothing is carried).
    if (from[t] >= 0 && keep_decided) {
      wp.keep[t] = sw.keep[size_t(from[t])];
    } else {
      const RulePlace r = rule_place(target.objects[t], tkeys[t], src.phase, kv_indexed, src);
      rule_compute[t] = r.compute;
      wp.keep[t] = r.keep;
      if (from[t] < 0 || !r.decided) ++out->missing;
    }
  }

  carry(sw.hold_between_uses, from, uint8_t(0), &wp.hold_between_uses);
  carry(sw.host_pageable, from, uint8_t(0), &wp.host_pageable);
  carry(sw.host_file_backed, from, uint8_t(0), &wp.host_file_backed);
  carry(sw.moves_off_device_in_other_phase, from, uint8_t(0), &wp.moves_off_device_in_other_phase);
  carry(sw.host_tier, from, int8_t(FLYX_RES_HOST_UNSPECIFIED), &wp.host_tier);
  if (!sw.compute_target.empty()) {
    carry(sw.compute_target, from, uint8_t(FLYX_RES_COMPUTE_GPU), &wp.compute_target);
    for (size_t t = 0; t < N; ++t) {
      if (from[t] < 0) wp.compute_target[t] = rule_compute[t];
    }
  } else if (!keep_decided) {
    wp.compute_target = rule_compute;  // the CPU targets the key sets name
  }
  if (!sw.ownership.empty()) {
    carry(sw.ownership, from, OwnershipPolicy::keep_host_for_streaming, &wp.ownership);
    for (size_t t = 0; t < N; ++t) {
      if (from[t] < 0) wp.ownership[t] = rule_ownership(target.objects[t], wp.keep[t]);
    }
  }
  // A VRAM-only tier carried onto a placement the rules chose (the source's keep was cleared) holds only where the
  // object needs no host copy; the source's own placements keep their tiers (a lent decode row is device-only).
  if (!keep_decided) {
    for (size_t t = 0; t < wp.host_tier.size(); ++t) {
      if (wp.host_tier[t] == int8_t(FLYX_RES_HOST_NONE) &&
          (wp.keep[t] == Keep::streamed || wp.keep[t] == Keep::host_read)) {
        wp.host_tier[t] = int8_t(FLYX_RES_HOST_UNSPECIFIED);
      }
    }
  }
  return true;
}

void project_by_key_sets(const WalkSource& src, const ResourceManifest& target, const std::vector<uint64_t>& tkeys,
                         bool kv_indexed, PassProjection* out) {
  const WalkPlan& sw = *src.walk_plan;
  const size_t N = target.objects.size();
  out->source = ProjectionSource::key_sets;
  std::vector<Keep> keep(N);
  std::vector<uint8_t> compute(N);
  int undecided = 0;
  for (size_t t = 0; t < N; ++t) {
    const RulePlace r = rule_place(target.objects[t], tkeys[t], src.phase, kv_indexed, src);
    keep[t] = r.keep;
    compute[t] = r.compute;
    if (!r.decided) ++undecided;
  }
  // The source's ids are adopted only where every id's placement is the one its key names.
  const char* bad = nullptr;
  bool agree = sw.keep.size() == N && arrays_sized(sw, N, &bad);
  for (size_t t = 0; agree && t < N; ++t) {
    if (sw.keep[t] != keep[t]) agree = false;
    if (keep[t] == Keep::host_read) {
      const uint8_t c = t < sw.compute_target.size() ? sw.compute_target[t] : uint8_t(FLYX_RES_COMPUTE_GPU_HOST_READ);
      if (c != compute[t]) agree = false;
    }
  }
  WalkPlan& wp = out->wp;
  if (agree) {
    const int pull = wp.pull_ahead, stage = wp.stage_ahead;
    wp = sw;
    wp.pull_ahead = pull;
    wp.stage_ahead = stage;
    out->per_id_adopted = true;
    return;
  }
  wp.keep = std::move(keep);
  wp.compute_target = std::move(compute);
  if (!sw.ownership.empty()) {
    wp.ownership.resize(N);
    for (size_t t = 0; t < N; ++t) wp.ownership[t] = rule_ownership(target.objects[t], wp.keep[t]);
  }
  out->missing = undecided;
  out->per_id_adopted = false;
}

// The session's host-tier facts over every object whose tier the plan left open; returns whether anything changed.
bool apply_host_tier_facts(const ResourceManifest& target, const std::vector<uint64_t>& tkeys, int phase, bool manual,
                           const HostTierFacts& f, WalkPlan* wp) {
  const size_t N = target.objects.size();
  bool tier_changed = false;
  auto set_pageable = [&](size_t id, uint8_t v) {
    const uint8_t cur = id < wp->host_pageable.size() ? wp->host_pageable[id] : 0;
    if (cur == v) return;
    if (wp->host_pageable.size() != N) wp->host_pageable.assign(N, 0);  // empty: every host copy pinned
    wp->host_pageable[id] = v;
    tier_changed = true;
  };
  // Read in place by another phase the session publishes: pinned (a prefill pass's K/V the plan put in pageable RAM
  // stays there: its write-backs stream through the pageable pool, decode re-tiers it when it reads it).
  if (f.session_pinned_keys && !f.session_pinned_keys->empty() && !wp->host_pageable.empty()) {
    for (size_t id = 0; id < N; ++id) {
      if (!tier_open(*wp, id) || wp->host_pageable[id] == 0 || !has(f.session_pinned_keys, tkeys[id])) continue;
      if (phase == 0 && target.objects[id].kind == ObjectKind::kv_exact) continue;
      set_pageable(id, 0);
    }
  }
  // Tiers fixed at load: every host copy (K/V aside, which each plan places) is where load put it; host_read: pinned.
  if (f.fixed) {
    for (size_t id = 0; id < N; ++id) {
      if (!tier_open(*wp, id) || target.objects[id].kind == ObjectKind::kv_exact) continue;
      const bool pageable = id < wp->keep.size() && wp->keep[id] != Keep::host_read &&
                            has(f.fixed_pageable_keys, tkeys[id]);
      set_pageable(id, pageable ? 1 : 0);
    }
  }
  bool changed = tier_changed;
  if (tier_changed && wp->stage_ahead != 0) {
    bool any_staged = false;
    for (size_t id = 0; id < N && !any_staged; ++id) {
      any_staged = wp->keep[id] == Keep::streamed && host_copy_pageable(*wp, id);
    }
    if (!any_staged) wp->stage_ahead = 0;  // nothing left to stage
  }
  // A resident another phase moves off the device keeps its host copy, by key, where the plan made no such decision:
  // no ownership and no moves_off decisions at all, or a manual plan's resident that is not single_copy (rules may mix
  // single_copy and ordinary residents). Set bits stand; a solve's own mask or ownership is its pricing, never filled.
  const bool undecided = wp->moves_off_device_in_other_phase.empty() && wp->ownership.empty();
  if (phase == 0 && (undecided || manual) && f.other_phase_off_gpu_keys && !f.other_phase_off_gpu_keys->empty()) {
    std::vector<uint8_t>& moves = wp->moves_off_device_in_other_phase;
    for (size_t id = 0; id < N; ++id) {
      if (wp->keep[id] != Keep::resident || !has(f.other_phase_off_gpu_keys, tkeys[id])) continue;
      if (id < wp->ownership.size() && wp->ownership[id] == OwnershipPolicy::single_copy) continue;
      if (id < moves.size() && moves[id] != 0) continue;
      if (moves.size() != N) moves.assign(N, 0);
      moves[id] = 1;
      changed = true;
    }
  }
  return changed;
}

}  // namespace

uint64_t contract_granule_bytes(const PassWalkContract& c) {
  return (c.vmm && c.vmm->granule_bytes > 0) ? c.vmm->granule_bytes : c.held_granule_bytes;
}

WalkOptions pass_walk_options(const PassWalkContract& c) {
  WalkOptions o;
  o.vmm = c.vmm;
  o.held_granule_bytes = contract_granule_bytes(c);
  o.stream_arena_kind_mask = c.active_classes_mask;
  o.include_workspace_in_arena = c.phase == 0;
  o.include_lent_in_arena = c.phase == 0 && c.include_lent_in_arena;
  o.exclude_decode_lent_rows = c.phase == 1;
  o.pack_resident_weights_in_pool = true;
  o.carried_prefill_bytes = c.phase == 0 ? c.carried_prefill_bytes : 0;
  o.stage_ring_floor_bytes = c.phase == 0 ? c.stage_ring_floor_bytes : 0;
  return o;
}

bool same_walk_plan(const WalkPlan& a, const WalkPlan& b) {
  if (a.cold_splits.size() != b.cold_splits.size()) return false;
  if (!a.cold_splits.empty() && std::memcmp(a.cold_splits.data(), b.cold_splits.data(),
                                            a.cold_splits.size() * sizeof(flyx_cold_split))) return false;
  return a.pull_ahead == b.pull_ahead && a.stage_ahead == b.stage_ahead &&
         a.disable_own_graphs == b.disable_own_graphs && a.keep == b.keep &&
         a.hold_between_uses == b.hold_between_uses && a.host_pageable == b.host_pageable &&
         a.host_file_backed == b.host_file_backed &&
         a.moves_off_device_in_other_phase == b.moves_off_device_in_other_phase &&
         a.compute_target == b.compute_target && a.ownership == b.ownership && a.host_tier == b.host_tier;
}

uint64_t pass_layout_hash(const ResourceManifest& m, const WalkPlan& wp, const HandPlanShape& shape, int phase,
                          uint32_t active_classes_mask, bool kv_indexed) {
  uint64_t h = compute_plan_layout_hash(m, wp, shape, phase, active_classes_mask, kv_indexed);
  const auto mix_flags = [&h](const std::vector<uint8_t>& flags, uint64_t tag) {
    bool any = false;
    for (uint8_t f : flags) any = any || f != 0;
    if (!any) return;
    h = (h ^ tag) * 0x100000001b3ull;
    for (size_t i = 0; i < flags.size(); ++i) {
      if (flags[i] != 0) h = (h ^ (uint64_t(i) + 1)) * 0x100000001b3ull;
    }
  };
  mix_flags(wp.moves_off_device_in_other_phase, 0x6d6f7665735f6f66ull);  // "moves_of"
  mix_flags(wp.host_file_backed, 0x66696c655f626b64ull);                  // "file_bkd"
  return h;
}

ProjectionIndexMap build_projection_index_map(const ResourceManifest* source, const ResourceManifest& target) {
  ProjectionIndexMap map;
  map.source = source;
  map.target = &target;
  const size_t N = target.objects.size();
  map.target_keys.resize(N);
  {
    ManifestKeys seen(N);
    for (size_t i = 0; i < N; ++i) {
      const ResourceObject& o = target.objects[i];
      if (o.id != int(i)) {
        map.target_error = "walk projection: target manifest object ids are not positions";
        return map;
      }
      map.target_keys[i] = object_key_of(o);
      if (!seen.insert(map.target_keys[i])) {
        map.target_error = "walk projection: two target objects share one stable key (" + o.name + ")";
        return map;
      }
    }
  }
  if (!source) return map;
  // The target above has unique keys and positional ids. Equal ordered keys prove the same for the source without
  // building a second hash table.
  const auto& objects = source->objects;
  map.same_keys = objects.size() == N &&
                  (source == &target || std::equal(objects.begin(), objects.end(), target.objects.begin(),
                                                   [](const auto& a, const auto& b) {
                                                     return a.id == b.id && object_key_of(a) == object_key_of(b);
                                                   }));
  if (map.same_keys) {
    map.identity = true;
    map.matched = int(N);
    return map;
  }
  const size_t S = objects.size();
  ManifestKeyIndex source_id(S);
  for (size_t i = 0; i < S; ++i) {
    const ResourceObject& o = objects[i];
    if (o.id != int(i)) {
      map.source_error = "walk projection: source manifest object ids are not positions";
      return map;
    }
    if (!source_id.insert(object_key_of(o), int(i))) {
      map.source_error = "walk projection: two source objects share one stable key (" + o.name + ")";
      return map;
    }
  }
  map.from.assign(N, -1);
  map.identity = S == N;
  for (size_t t = 0; t < N; ++t) {
    const int id = source_id.find(map.target_keys[t]);
    if (id < 0) {
      map.identity = false;
      continue;
    }
    map.from[t] = id;
    ++map.matched;
    if (id != int(t)) map.identity = false;
  }
  return map;
}

PassProjection project_by_index_map(const WalkSource& src, const ResourceManifest& target,
                                    const ProjectionIndexMap& map, bool target_kv_indexed, const HostTierFacts& facts) {
  PassProjection out;
  if (!src.walk_plan) {
    out.error = "walk projection: no source walk plan";
    return out;
  }
  if (map.target != &target || map.source != src.manifest) {
    out.error = "walk projection: the index map was built for other manifests";
    return out;
  }
  if (!map.target_error.empty()) {
    out.error = map.target_error;
    return out;
  }
  const WalkPlan& sw = *src.walk_plan;
  const size_t N = target.objects.size();
  const std::vector<uint64_t>& tkeys = map.target_keys;
  out.wp.cold_splits = sw.cold_splits;
  out.wp.pull_ahead = sw.pull_ahead;
  out.wp.stage_ahead = sw.stage_ahead;
  out.wp.disable_own_graphs = sw.disable_own_graphs;

  const char* bad = nullptr;
  if (src.manifest) {
    const bool aligned = map.same_keys && N && sw.keep.size() == N && arrays_sized(sw, N, &bad);
    if (aligned) {
      out.source = ProjectionSource::own;
      out.wp = sw;
      out.per_id_adopted = true;
    } else if (!project_by_manifest(src, target, map, target_kv_indexed, &out)) {
      return out;
    }
  } else if (sw.keep.size() == N && N > 0 && arrays_sized(sw, N, &bad) &&
             compute_plan_layout_hash(target, sw, src.shape, src.phase, src.hashed_classes_mask, src.kv_indexed) ==
                 src.layout_hash) {
    // The plan's own hash, over the target's keys in order and every decision: the ids are the plan's.
    out.source = ProjectionSource::own;
    out.wp = sw;
    out.per_id_adopted = true;
  } else if (src.hand_plan) {
    WalkPlan wp = floor_plan(target);
    std::string why;
    if (!build_hand_plan_walk(*src.hand_plan, target, &wp, &why)) {
      out.error = "walk projection: the manual plan does not apply to this pass: " + why;
      return out;
    }
    out.source = ProjectionSource::hand_rules;
    out.wp = std::move(wp);
  } else {
    project_by_key_sets(src, target, tkeys, target_kv_indexed, &out);
  }

  out.retiered = apply_host_tier_facts(target, tkeys, src.phase, src.hand_plan != nullptr, facts, &out.wp);
  out.same_as_source = out.source == ProjectionSource::own && same_walk_plan(out.wp, sw);
  out.ok = true;
  return out;
}

PassProjection project_pass_walk_plan(const WalkSource& src, const ResourceManifest& target, bool target_kv_indexed,
                                      const HostTierFacts& facts) {
  if (!src.walk_plan) {
    PassProjection out;
    out.error = "walk projection: no source walk plan";
    return out;
  }
  return project_by_index_map(src, target, build_projection_index_map(src.manifest, target), target_kv_indexed,
                              facts);
}

}  // namespace flyx::plan
