// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/plan/formula/footprint.h"

namespace flyx::plan {
using namespace interfaces;
void FlatResourcePlan::rebind_pointers() {
  for (size_t i = 0; i < names.size() && i < objects.size(); ++i) objects[i].name = names[i].c_str();
  auto bind = [](auto& data, auto& count, const auto& src) {
    data = src.empty() ? nullptr : src.data();
    count = uint32_t(src.size());
  };
  bind(header.objects, header.n_objects, objects);
  bind(header.steps, header.n_steps, steps);
  bind(header.pieces, header.n_pieces, pieces);
  bind(header.pull_before_first, header.n_pull_before_first, pull_before_first);
  bind(header.stage_before_first, header.n_stage_before_first, stage_before_first);
  bind(header.resident_spans, header.n_resident_spans, resident_spans);
  bind(header.resident, header.n_resident, resident_slots);
  bind(header.clobbers, header.n_clobbers, clobbers);
  bind(header.cold_splits, header.n_cold_splits, cold_splits);
}
flyx_res_layout FlatResourcePlan::make_layout(uint64_t va) const {
  flyx_res_layout l{};
  l.struct_size = sizeof(l);
  l.session_id = header.session_id;
  l.objects = header.objects;
  l.n_objects = header.n_objects;
  l.resident = header.resident;
  l.n_resident = header.n_resident;
  l.resident_spans = header.resident_spans;
  l.n_resident_spans = header.n_resident_spans;
  l.cold_splits = header.cold_splits;
  l.n_cold_splits = header.n_cold_splits;
  l.device_pool_va_bytes = va;
  l.max_workspace_bytes = header.max_workspace_bytes;
  l.held_peak_bytes = header.held_peak_bytes;
  l.pinned_peak_bytes = header.pinned_peak_bytes;
  l.pageable_peak_bytes = header.pageable_peak_bytes;
  l.device_budget_bytes = header.device_budget_bytes;
  return l;
}
FlatResourcePlan flatten_resource_plan(const ResourceManifest& m, const WalkResult& w, const ManifestRequest& req,
                                       uint64_t workspace, const std::unordered_map<uint64_t, uint64_t>* maxima,
                                       const WalkPlan* wp, const StreamArenaPlan* arena, const PoolLayout* pool,
                                       const PoolLayout* previous, bool promote) {
  FlatResourcePlan f;
  auto& h = f.header;
  h.struct_size = sizeof(h);
  h.session_id = req.session_id;
  f.is_decode = req.phase == ManifestPhase::decode;
  h.rows = req.rows;
  h.pass_rows = req.pass_rows;
  h.sub_rows = req.sub_rows;
  h.order = int(req.order);
  h.max_workspace_bytes = workspace;
  h.held_peak_bytes = w.held_peak_bytes;
  h.pinned_peak_bytes = w.host_peak_bytes;
  h.pageable_peak_bytes = w.host_pageable_peak_bytes;
  h.carried_prefill_bytes = w.carried_prefill_bytes;
  h.stage_ring_bytes = w.stage_ring_bytes;
  WalkPlan fallback;
  if (!wp) {
    fallback = floor_plan(m);
    wp = &fallback;
  }
  StreamArenaPlan packed;
  if (!arena && (w.stream_arena_bytes || w.h2d_total)) {
    StreamArenaOptions options;
    options.carried_prefill_bytes = w.carried_prefill_bytes;
    options.include_workspace = !f.is_decode;
    packed = plan_stream_arena(m, *wp, w, options);
    if (packed.valid) arena = &packed;
  }
  if (wp) {
    h.pull_ahead = wp->pull_ahead;
    h.stage_ahead = wp->stage_ahead;
    f.cold_splits = wp->cold_splits;
  }
  if (arena) {
    h.stream_arena_bytes = arena->arena_bytes;
    h.stream_arena_align = arena->alignment_bytes;
  }
  // The runtime needs an offset for every pool-resident weight even when a caller
  // supplies only a walk. Explicit layouts, including fixed VA slots, take precedence.
  PoolLayout implicit;
  if (!pool && (f.is_decode || arena != &packed)) {
    PoolLayoutRequest request;
    for (auto& o : m.objects)
      if (is_weight_object_kind(o.kind) && wp->keep[o.id] == Keep::resident) request.objects.push_back(o.id);
    implicit = build_pool_layout(m, request);
    for (auto& s : implicit.slots) {
      s.dual_copy =
          size_t(s.object_id) >= wp->ownership.size() || wp->ownership[s.object_id] != OwnershipPolicy::single_copy;
      if (arena) s.offset += ceil_granules(arena->arena_bytes, kPoolSlotAlignment) * kPoolSlotAlignment;
    }
    pool = &implicit;
  }
  auto slots = pool ? slots_by_object(*pool, m.objects.size()) : std::vector<const PoolSlotLayout*>(m.objects.size());
  for (auto& o : m.objects) {
    size_t id = o.id;
    flyx_res_object a{};
    a.id = o.id;
    a.kind = int(o.kind);
    a.owner_index = o.owner.index;
    a.owner_kind = int(o.owner.kind);
    a.part = o.part;
    a.slices = o.slices;
    a.persistent = o.persistent;
    a.bytes = o.bytes;
    a.key = object_key_of(o);
    a.max_bytes = a.bytes;
    if (maxima) {
      auto it = maxima->find(a.key);
      if (it != maxima->end()) a.max_bytes = std::max(a.max_bytes, it->second);
    }
    a.keep = wp && id < wp->keep.size() ? int(wp->keep[id]) : int(Keep::resident);
    a.resident = a.keep == int(Keep::resident);
    a.host_tier = (id < wp->host_tier.size() || id < wp->host_pageable.size() || id < wp->ownership.size())
                      ? resolved_host_tier(*wp, o.id)
                      : FLYX_RES_HOST_UNSPECIFIED;
    a.compute_target = wp && id < wp->compute_target.size() ? wp->compute_target[id]
                       : a.keep == int(Keep::host_read)     ? FLYX_RES_COMPUTE_GPU_HOST_READ
                                                            : FLYX_RES_COMPUTE_GPU;
    a.release_source_on_move = wp && id < wp->ownership.size() && wp->ownership[id] == OwnershipPolicy::single_copy;
    a.expert_first = o.expert_first;
    a.expert_count = o.expert_count;
    f.objects.push_back(a);
    f.names.push_back(o.name);
    if (a.resident) {
      auto* slot = slots[id];
      f.resident_slots.push_back({o.id, slot && slot->dual_copy ? FLYX_RES_SLOT_DUAL_COPY : 0u,
                                  slot ? slot->offset : FLYX_RES_FIXED_VA, slot ? slot->bytes : o.bytes});
    }
  }
  using Key = std::tuple<int, int, int, uint64_t, uint64_t, bool>;
  std::map<Key, const StreamLifetime*> starts;
  if (arena)
    for (auto& l : arena->lifetimes) {
      starts[{l.acquire_step, l.object, l.slice, l.piece_offset, l.bytes, l.from_pull}] = &l;
      starts[{l.release_step, l.object, l.slice, l.piece_offset, l.bytes, false}] = &l;
    }
  auto flatten = [&](const auto& src, auto& dst, int t, int mode = 0) {
    for (auto q : src) {
      flyx_res_piece a{q.object, q.slice, q.bytes, q.offset, FLYX_RES_NO_ARENA_OFFSET, -1, 0};
      if (arena && mode) {
        auto it = starts.find({t, q.object, q.slice, q.offset, q.bytes, mode == 1});
        if (it != starts.end()) {
          auto& l = *it->second;
          a.arena_offset = l.arena_offset;
          a.copy_group = l.coalesced_block_id;
        }
      }
      dst.push_back(a);
    }
  };
  flatten(w.resident_spans, f.resident_spans, -1);
  flatten(w.pull_before_first, f.pull_before_first, -1, 1);
  flatten(w.stage_before_first, f.stage_before_first, -1);
  for (int t = 0; t < int(w.steps.size()); ++t) {
    const auto& s = m.steps[t];
    const auto& data = w.steps[t];
    flyx_res_step a{};
    a.kind = int(s.kind);
    a.visit = s.visit;
    a.physical_layer = s.physical_layer;
    a.chunk = s.chunk;
    a.slice = s.slice;
    a.rows = s.rows;
    a.workspace_bytes = s.workspace_bytes();
    a.workspace_carry_bytes = s.workspace_carry_bytes;
    h.max_workspace_bytes = std::max(h.max_workspace_bytes, a.workspace_bytes);
    a.workspace_arena_offset = arena && size_t(t) < arena->step_workspace_offsets.size()
                                   ? arena->step_workspace_offsets[t]
                                   : FLYX_RES_NO_ARENA_OFFSET;
    auto put = [&](auto& src, uint32_t& off, uint32_t& count, int mode = 0) {
      off = uint32_t(f.pieces.size());
      count = uint32_t(src.size());
      flatten(src, f.pieces, t, mode);
    };
    put(data.pull_for_next, a.pull_offset, a.pull_count, 1);
    put(data.allocate, a.alloc_offset, a.alloc_count, 2);
    put(data.write_back, a.write_back_offset, a.write_back_count);
    put(data.release, a.release_offset, a.release_count, 3);
    put(data.release_host, a.host_release_offset, a.host_release_count);
    put(data.stage, a.stage_offset, a.stage_count);
    f.steps.push_back(a);
  }
  if (!f.is_decode && previous && previous->valid && !previous->slots.empty()) {
    // Fence the actual writes submitted to the backend, including scratch
    // and pulls before first use. A surviving slot is never written.
    std::vector<StepArenaWrite> writes;
    if (h.carried_prefill_bytes) writes.push_back({0, 0, h.carried_prefill_bytes, -1});
    auto prior = slots_by_object(*previous, m.objects.size());
    for (const auto& s : f.resident_slots) {
      const auto* old = prior[s.object];
      if (s.pool_offset == FLYX_RES_FIXED_VA || (old && old->offset == s.pool_offset && old->bytes == s.bytes)) continue;
      writes.push_back({0, s.pool_offset, s.pool_offset + s.bytes, s.object});
    }
    std::vector<StreamedPull> pulls;
    std::vector<flyx_res_piece*> pieces;
    auto record = [&](int t, flyx_res_piece& p, bool pull) {
      if (!p.bytes || p.arena_offset == FLYX_RES_NO_ARENA_OFFSET) return;
      writes.push_back({t, p.arena_offset, p.arena_offset + p.bytes, p.object});
      if (pull && promote) {
        pulls.push_back({p.object, t, p.arena_offset, p.offset, p.bytes});
        pieces.push_back(&p);
      }
    };
    for (auto& p : f.pull_before_first) record(0, p, true);
    for (int t = 0; t < int(f.steps.size()); ++t) {
      const auto& s = f.steps[t];
      if (s.workspace_bytes && s.workspace_arena_offset != FLYX_RES_NO_ARENA_OFFSET)
        writes.push_back({t, s.workspace_arena_offset, s.workspace_arena_offset + s.workspace_bytes, -1});
      for (uint32_t i = 0; i < s.alloc_count; ++i) record(t, f.pieces[s.alloc_offset + i], false);
      for (uint32_t i = 0; i < s.pull_count; ++i) record(t, f.pieces[s.pull_offset + i], true);
    }
    for (auto c : clobber_list(*previous, writes))
      f.clobbers.push_back({c.object_id, c.first_write_step, uint8_t(c.action), {}});
    if (!pulls.empty()) {
      compute_in_place_promotions(*previous, writes, pulls);
      for (size_t i = 0; i < pulls.size(); ++i)
        if (pulls[i].promote_in_place) pieces[i]->flags |= FLYX_RES_PIECE_PROMOTE;
    }
  }
  f.rebind_pointers();
  return f;
}
uint64_t simulate_flat_plan_held_peak(const flyx_res_pass_plan& p, bool bound, uint32_t mask, uint64_t g,
                                      uint64_t mapped, int* at) {
  if (at) *at = -1;
  if (!g) return 0;
  auto round = [g](uint64_t n) { return ceil_granules(n, g) * g; };
  std::vector<bool> pooled(p.n_objects);
  uint64_t pool = std::max(p.stream_arena_bytes, mapped), held = 0;
  for (uint32_t i = 0; i < p.n_resident; i++) {
    auto& s = p.resident[i];
    if (s.pool_offset != FLYX_RES_FIXED_VA) {
      pool = std::max(pool, s.pool_offset + s.bytes);
      pooled[s.object] = true;
    }
  }
  auto active = [&](int i) {
    auto& o = p.objects[i];
    return (mask & (1u << o.kind)) &&
           !(bound && lives_in_decode_seq_allocation(ObjectKind(o.kind), OwnerKind(o.owner_kind)));
  };
  std::vector<uint64_t> end(p.n_objects);
  for (uint32_t i = 0; i < p.n_resident_spans; i++) {
    auto& q = p.resident_spans[i];
    auto& hi = end[q.object];
    if (p.objects[q.object].resident && active(q.object)) {
      auto next = round(q.offset + q.bytes);
      if (next > hi) held += next - std::max(hi, q.offset / g * g);
      hi = std::max(next, hi);
    }
  }
  for (uint32_t i = 0; i < p.n_objects; i++)
    if (p.objects[i].resident && !pooled[i] && !end[i] && active(i)) held += round(p.objects[i].bytes);
  held += round(pool);
  PieceFifo queue(ResourceManifest{});
  auto open = [&](auto& q) {
    if (!active(q.object)) return;
    int charged = q.arena_offset == FLYX_RES_NO_ARENA_OFFSET;
    queue.push({q.object, q.slice, q.bytes, q.offset}, charged);
    if (charged) held += round(q.bytes);
  };
  for (uint32_t i = 0; i < p.n_pull_before_first; i++) open(p.pull_before_first[i]);
  uint64_t peak = 0;
  for (uint32_t i = 0; i < p.n_steps; i++) {
    auto& s = p.steps[i];
    for (uint32_t j = 0; j < s.pull_count; j++) open(p.pieces[s.pull_offset + j]);
    for (uint32_t j = 0; j < s.alloc_count; j++) open(p.pieces[s.alloc_offset + j]);
    auto now = held + (s.workspace_arena_offset == FLYX_RES_NO_ARENA_OFFSET ? round(s.workspace_bytes) : 0);
    if (now > peak) {
      peak = now;
      if (at) *at = int(i);
    }
    for (uint32_t j = 0; j < s.release_count; j++) {
      auto q = p.pieces[s.release_offset + j];
      if (queue.pop({q.object, q.slice, q.bytes, q.offset}) > 0) held -= round(q.bytes);
    }
  }
  return std::max(peak, held);
}
}  // namespace flyx::plan
