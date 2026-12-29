// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// flatten_resource_plan (core/plan/resource_walk.h): a walk, its arena and its pool's layout as the flat arrays the
// backend executes (flyx_res_pass_plan, include/flyx/backend_abi.h).
#include <algorithm>
#include <map>
#include <span>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

#include "core/plan/manifest_objects.h"
#include "core/plan/pool_layout.h"
#include "core/plan/resource_walk.h"
#include "core/plan/stream_arena.h"

namespace flyx::plan {
namespace {

using interfaces::ManifestPhase;
using interfaces::ManifestRequest;
using interfaces::ObjectKind;
using interfaces::ResourceManifest;
using interfaces::ResourceObject;

int32_t abi_keep(Keep k) {
  switch (k) {
    case Keep::resident: return FLYX_RES_KEEP_RESIDENT;
    case Keep::streamed: return FLYX_RES_KEEP_STREAMED;
    case Keep::lent: return FLYX_RES_KEEP_LENT;
    case Keep::host_read: return FLYX_RES_KEEP_HOST_READ;
  }
  return FLYX_RES_KEEP_STREAMED;
}

flyx_res_piece flat_piece(const Piece& p, uint64_t arena_offset = FLYX_RES_NO_ARENA_OFFSET, int32_t copy_group = -1) {
  flyx_res_piece f{};
  f.object = p.object;
  f.slice = p.slice;
  f.bytes = p.bytes;
  f.offset = p.offset;
  f.arena_offset = arena_offset;
  f.copy_group = copy_group;
  return f;
}

bool in_arena(const flyx_res_piece& p) { return p.bytes > 0 && p.arena_offset != FLYX_RES_NO_ARENA_OFFSET; }

// Where the pieces the walk lists lie in the arena.  Each object's lifetimes are linked once, in acquire order: a whole
// weight usually has one, and equal pieces used again take theirs one after another, for their allocations and for
// their releases apart.
class ArenaAddresses {
 public:
  ArenaAddresses(const std::vector<StreamLifetime>& lifetimes, size_t n_objects)
      : lifetimes_(lifetimes), first_(n_objects, -1), links_(lifetimes.size()) {
    for (size_t i = links_.size(); i-- > 0;) {
      const size_t object = size_t(lifetimes[i].object);
      if (object >= first_.size()) continue;
      links_[i] = {first_[object], lifetimes[i].from_pull, false};
      first_[object] = int(i);
    }
  }

  uint64_t allocated(int step, const Piece& p) {
    return take(step, p, &StreamLifetime::acquire_step, &Link::allocated);
  }
  uint64_t released(int step, const Piece& p) {
    return take(step, p, &StreamLifetime::release_step, &Link::released);
  }

  // A write-back may cover part of what is there.
  uint64_t written_back(int step, const Piece& p) const {
    if (p.bytes == 0) return FLYX_RES_NO_ARENA_OFFSET;
    for (int i = first_of(p); i >= 0; i = links_[size_t(i)].next) {
      const StreamLifetime& lt = lifetimes_[size_t(i)];
      if (lt.slice == p.slice && lt.first_live_step <= step && step <= lt.release_step && p.offset >= lt.piece_offset &&
          p.offset < lt.piece_offset + lt.bytes) {
        return lt.arena_offset + (p.offset - lt.piece_offset);
      }
    }
    return FLYX_RES_NO_ARENA_OFFSET;
  }

 private:
  struct Link {
    int next;
    bool allocated, released;
  };

  int first_of(const Piece& p) const { return size_t(p.object) < first_.size() ? first_[size_t(p.object)] : -1; }

  uint64_t take(int step, const Piece& p, int StreamLifetime::*at, bool Link::*taken) {
    for (int i = first_of(p); i >= 0; i = links_[size_t(i)].next) {
      const StreamLifetime& lt = lifetimes_[size_t(i)];
      if (links_[size_t(i)].*taken || lt.*at != step || lt.slice != p.slice || lt.piece_offset != p.offset ||
          lt.bytes != p.bytes) {
        continue;
      }
      links_[size_t(i)].*taken = true;
      return lt.arena_offset;
    }
    return FLYX_RES_NO_ARENA_OFFSET;
  }

  const std::vector<StreamLifetime>& lifetimes_;
  std::vector<int> first_;  // per object, its first lifetime (-1: none)
  std::vector<Link> links_;
};

// What stands for an arena that could not be planned: it holds nothing.
const StreamArenaPlan& no_arena() {
  static const StreamArenaPlan none = [] {
    StreamArenaPlan a;
    a.valid = false;
    return a;
  }();
  return none;
}

// Writes the plan's parts in the order their functions stand: each reads those before it.
class Flattener {
 public:
  // `planned`: a plan was given; without one `plan` is the floor's, and nothing is resident.
  Flattener(const ResourceManifest& m, const WalkResult& walk, const ManifestRequest& request, const WalkPlan& plan,
            bool planned, const StreamArenaPlan& arena)
      : m_(m), walk_(walk), request_(request), plan_(plan), planned_(planned), arena_(arena.valid ? arena : no_arena()),
        addresses_(arena_.lifetimes, m.objects.size()) {}

  void add_objects(const std::unordered_map<uint64_t, uint64_t>* max_object_bytes) {
    out_.objects.reserve(m_.objects.size());
    size_t name_bytes = 0;
    for (const ResourceObject& o : m_.objects) name_bytes += o.name.size() + 1;
    out_.names.reserve(m_.objects.size(), name_bytes);
    for (const ResourceObject& o : m_.objects) {
      flyx_res_object f = flat_object(o);
      if (max_object_bytes) {
        const auto it = max_object_bytes->find(f.key);
        if (it != max_object_bytes->end()) f.max_bytes = std::max(f.max_bytes, it->second);
      }
      out_.names.emplace_back(o.name);
      out_.objects.push_back(f);
    }
  }

  void add_steps() {
    add_pulls(walk_.pull_before_first, arena_.pull_before_first_copies, out_.pull_before_first);
    for (const Piece& p : walk_.stage_before_first) out_.stage_before_first.push_back(flat_piece(p));
    out_.steps.reserve(m_.steps.size());
    for (size_t i = 0; i < m_.steps.size(); ++i) {
      const interfaces::ResourceStep& st = m_.steps[i];
      flyx_res_step f{};
      f.kind = int32_t(st.kind);
      f.visit = st.visit;
      f.physical_layer = st.physical_layer;
      f.chunk = st.chunk;
      f.slice = st.slice;
      f.rows = st.rows;
      f.workspace_bytes = st.workspace_bytes();
      f.workspace_carry_bytes = st.workspace_carry_bytes;
      f.workspace_arena_offset = i < arena_.step_workspace_offsets.size() ? arena_.step_workspace_offsets[i]
                                                                          : FLYX_RES_NO_ARENA_OFFSET;
      if (i < walk_.steps.size()) add_lists(int(i), walk_.steps[i], f);
      out_.steps.push_back(f);
    }
  }

  void write_header(uint64_t max_workspace_bytes) {
    out_.is_decode = request_.phase == ManifestPhase::decode;
    flyx_res_pass_plan& h = out_.header;
    h.struct_size = uint32_t(sizeof(flyx_res_pass_plan));
    h.round_graphs = out_.is_decode ? round_graph_bits(m_, plan_, walk_) : 0u;
    h.session_id = request_.session_id;
    h.rows = request_.rows;
    h.pass_rows = request_.pass_rows;
    h.sub_rows = request_.sub_rows;
    h.order = request_.order == interfaces::ManifestOrder::layer_by_layer ? 1 : 0;
    h.pull_ahead = planned_ ? plan_.pull_ahead : 0;
    h.stage_ahead = planned_ ? plan_.stage_ahead : 0;
    h.max_workspace_bytes = max_workspace_bytes;
    for (const flyx_res_step& s : out_.steps) {
      h.max_workspace_bytes = std::max(h.max_workspace_bytes, s.workspace_bytes);
    }
    h.held_peak_bytes = walk_.held_peak_bytes;
    h.pinned_peak_bytes = walk_.host_peak_bytes;
    h.pageable_peak_bytes = walk_.host_pageable_peak_bytes;
    h.stage_ring_bytes = walk_.stage_ring_bytes;
    h.stream_arena_bytes = arena_.arena_bytes;
    h.stream_arena_offset = arena_.pool_offset;
    h.stream_arena_align = arena_.alignment_bytes;
    h.carried_prefill_bytes = arena_.valid ? arena_.carried_prefill_bytes : walk_.carried_prefill_bytes;
    for (const Piece& p : walk_.resident_spans) out_.resident_spans.push_back(flat_piece(p));
    out_.cold_splits = plan_.cold_splits;
  }

  // The core-owned slots of the resident objects: fixed-VA markers, then the pool's, 256B-aligned.  Without a layout
  // that holds, `active`, the pool is laid out here, a prompt's around the decode's slots.
  void add_resident_slots(const PoolLayout* active, const PoolLayout* decode) {
    PoolLayout own;
    if (!active || !active->valid) {
      own = lay_out_residents(decode);
      active = &own;
    }
    if (!active->valid) return;
    out_.resident_slots.reserve(active->fixed_objects.size() + active->slots.size());
    for (const int id : active->fixed_objects) {
      if (size_t(id) >= out_.objects.size() || out_.objects[size_t(id)].bytes == 0) continue;
      add_slot(id, FLYX_RES_FIXED_VA, out_.objects[size_t(id)].bytes, false);
    }
    for (const PoolSlotLayout& s : active->slots) {
      if (size_t(s.object_id) >= out_.objects.size() || s.bytes == 0) continue;
      add_slot(s.object_id, s.offset, s.bytes,
               s.dual_copy || ownership_is(size_t(s.object_id), OwnershipPolicy::keep_host_for_streaming));
    }
  }

  // What a prompt's pass does to the decode's slots: the ones it writes over, and, where asked, the pulls that land in
  // the slot the next decode wants.
  void add_clobbers(const PoolLayout& decode, bool promote) {
    const std::vector<StepArenaWrite> writes = pool_writes(decode);
    const std::vector<int> clobbered = clobber_list(decode, writes);
    out_.clobbers.assign(clobbered.begin(), clobbered.end());
    if (promote) mark_promotions(decode, writes);
  }

  FlatResourcePlan take() {
    out_.rebind_pointers();
    return std::move(out_);
  }

 private:
  bool ownership_is(size_t id, OwnershipPolicy policy) const {
    return id < plan_.ownership.size() && plan_.ownership[id] == policy;
  }

  flyx_res_object flat_object(const ResourceObject& o) const {
    const size_t id = size_t(o.id);
    // State the session holds is lent with nothing to lend: the walk gave it no piece, and a slot or a host copy would
    // be memory the sequence already holds.
    const Keep keep = held_by_session(o.kind, o.owner.kind) ? Keep::lent
                      : id < plan_.keep.size()              ? plan_.keep[id]
                                                            : Keep::streamed;
    const bool single_copy = ownership_is(id, OwnershipPolicy::single_copy);
    flyx_res_object f{};
    f.id = o.id;
    f.kind = int32_t(o.kind);
    f.owner_kind = int32_t(o.owner.kind);
    f.owner_index = o.owner.index;
    f.part = o.part;
    f.slices = o.slices;
    f.persistent = o.persistent ? 1 : 0;
    f.resident = planned_ && keep == Keep::resident ? 1 : 0;
    f.release_source_on_move = single_copy ? 1u : 0u;
    f.keep = abi_keep(keep);
    f.host_tier = id < plan_.host_tier.size()             ? int32_t(plan_.host_tier[id])
                  : keep == Keep::resident && single_copy ? int32_t(FLYX_RES_HOST_NONE)
                  : id >= plan_.host_pageable.size()      ? int32_t(FLYX_RES_HOST_UNSPECIFIED)
                  : plan_.host_pageable[id] != 0          ? int32_t(FLYX_RES_HOST_PAGEABLE)
                                                          : int32_t(FLYX_RES_HOST_PINNED);
    f.compute_target = id < plan_.compute_target.size() ? int32_t(plan_.compute_target[id])
                       : keep == Keep::host_read        ? int32_t(FLYX_RES_COMPUTE_GPU_HOST_READ)
                                                        : int32_t(FLYX_RES_COMPUTE_GPU);
    f.key = unscoped_object_key_of(o);
    f.bytes = o.bytes;
    f.max_bytes = o.bytes;
    f.expert_first = o.expert_first;
    f.expert_count = o.expert_count;
    return f;
  }

  // A pull list in the arena's copy order, so that a copy group's members are consecutive and back to back in the
  // arena; then the pulls the arena does not hold (their kind is not packed).
  void add_pulls(const std::vector<Piece>& pulls, const std::vector<CoalescedCopy>& copies,
                 std::vector<flyx_res_piece>& to) {
    std::map<std::tuple<int, int, uint64_t, uint64_t>, uint32_t> covered;
    for (const CoalescedCopy& c : copies) {
      for (const int id : c.lifetime_ids) {
        const StreamLifetime& lt = arena_.lifetimes[size_t(id)];
        to.push_back(flat_piece({lt.object, lt.slice, lt.bytes, lt.piece_offset}, lt.arena_offset, next_copy_group_));
        ++covered[{lt.object, lt.slice, lt.piece_offset, lt.bytes}];
      }
      ++next_copy_group_;
    }
    for (const Piece& p : pulls) {
      const auto it = covered.find({p.object, p.slice, p.offset, p.bytes});
      if (it != covered.end() && it->second > 0) {
        --it->second;
      } else {
        to.push_back(flat_piece(p));
      }
    }
  }

  // A step's lists, one after another in out_.pieces.
  void add_lists(int step, const StepWalk& w, flyx_res_step& f) {
    std::vector<flyx_res_piece>& pieces = out_.pieces;
    const auto add_list = [&](uint32_t& offset, uint32_t& count, const std::vector<Piece>& list, auto address) {
      offset = uint32_t(pieces.size());
      count = uint32_t(list.size());
      for (const Piece& p : list) pieces.push_back(flat_piece(p, address(p)));
    };
    const auto none = [](const Piece&) { return uint64_t(FLYX_RES_NO_ARENA_OFFSET); };
    static const std::vector<CoalescedCopy> kNoCopies;
    const bool copied = size_t(step) < arena_.step_pull_copies.size();
    f.pull_offset = uint32_t(pieces.size());
    add_pulls(w.pull_for_next, copied ? arena_.step_pull_copies[size_t(step)] : kNoCopies, pieces);
    f.pull_count = uint32_t(pieces.size()) - f.pull_offset;
    add_list(f.alloc_offset, f.alloc_count, w.allocate, [&](const Piece& p) { return addresses_.allocated(step, p); });
    add_list(f.write_back_offset, f.write_back_count, w.write_back,
             [&](const Piece& p) { return addresses_.written_back(step, p); });
    add_list(f.release_offset, f.release_count, w.release,
             [&](const Piece& p) { return addresses_.released(step, p); });
    add_list(f.host_release_offset, f.host_release_count, w.release_host, none);
    add_list(f.stage_offset, f.stage_count, w.stage, none);
  }

  PoolLayout lay_out_residents(const PoolLayout* decode) const {
    PoolLayoutRequest request;
    request.fixed_va.assign(m_.objects.size(), 0);
    for (size_t i = 0; i < out_.objects.size(); ++i) {
      const flyx_res_object& o = out_.objects[i];
      if (o.resident == 0 || o.bytes == 0) continue;
      request.objects.push_back(int(i));
      if (!is_weight_object_kind(ObjectKind(o.kind))) request.fixed_va[i] = 1;
    }
    if (request.objects.empty()) return {};
    return request_.phase == ManifestPhase::prefill
               ? build_prefill_resident_slots(m_, request, out_.header.stream_arena_bytes, decode)
               : build_pool_layout(m_, request);
  }

  void add_slot(int object, uint64_t pool_offset, uint64_t bytes, bool dual_copy) {
    flyx_res_slot s{};
    s.object = object;
    s.flags = dual_copy ? FLYX_RES_SLOT_DUAL_COPY : 0u;
    s.pool_offset = pool_offset;
    s.bytes = bytes;
    out_.resident_slots.push_back(s);
  }

  std::span<flyx_res_piece> pulls_of(const flyx_res_step& s) {
    return std::span(out_.pieces).subspan(s.pull_offset, s.pull_count);
  }
  std::span<flyx_res_piece> allocations_of(const flyx_res_step& s) {
    return std::span(out_.pieces).subspan(s.alloc_offset, s.alloc_count);
  }

  // Every range of the pool the pass writes, by step.  Before the first one it brings in the residents that are not in
  // their decode slot already.
  std::vector<StepArenaWrite> pool_writes(const PoolLayout& decode) {
    std::vector<StepArenaWrite> writes;
    const auto add = [&](int step, uint64_t at, uint64_t bytes, int object) {
      writes.push_back({step, at, at + bytes, object});
    };
    const flyx_res_pass_plan& h = out_.header;
    if (h.carried_prefill_bytes > 0) add(0, h.stream_arena_offset, h.carried_prefill_bytes, -1);
    // Every resident slot names an object of out_.objects.
    const std::vector<const PoolSlotLayout*> decode_slot = slots_by_object(decode, out_.objects.size());
    for (const flyx_res_slot& s : out_.resident_slots) {
      if (s.pool_offset == FLYX_RES_FIXED_VA || s.bytes == 0) continue;
      const PoolSlotLayout* d = decode_slot[size_t(s.object)];
      if (d && d->offset == s.pool_offset && d->bytes == s.bytes) continue;
      add(0, s.pool_offset, s.bytes, s.object);
    }
    const auto add_pieces = [&](int step, std::span<const flyx_res_piece> pieces) {
      for (const flyx_res_piece& p : pieces) {
        if (in_arena(p)) add(step, p.arena_offset, p.bytes, p.object);
      }
    };
    add_pieces(0, out_.pull_before_first);
    for (size_t i = 0; i < out_.steps.size(); ++i) {
      const flyx_res_step& s = out_.steps[i];
      if (s.workspace_bytes > 0 && s.workspace_arena_offset != FLYX_RES_NO_ARENA_OFFSET) {
        add(int(i), s.workspace_arena_offset, s.workspace_bytes, -1);
      }
      add_pieces(int(i), allocations_of(s));
      add_pieces(int(i), pulls_of(s));
    }
    return writes;
  }

  void mark_promotions(const PoolLayout& decode, const std::vector<StepArenaWrite>& writes) {
    std::vector<StreamedPull> pulls;
    std::vector<flyx_res_piece*> pieces;
    const auto collect = [&](int step, std::span<flyx_res_piece> list) {
      for (flyx_res_piece& p : list) {
        if (!in_arena(p)) continue;
        pulls.push_back({p.object, step, p.arena_offset, p.offset, p.bytes, false});
        pieces.push_back(&p);
      }
    };
    collect(0, out_.pull_before_first);
    for (size_t i = 0; i < out_.steps.size(); ++i) collect(int(i), pulls_of(out_.steps[i]));
    compute_in_place_promotions(decode, writes, pulls);
    for (size_t i = 0; i < pulls.size(); ++i) {
      if (pulls[i].promote_in_place) pieces[i]->flags |= FLYX_RES_PIECE_PROMOTE;
    }
  }

  const ResourceManifest& m_;
  const WalkResult& walk_;
  const ManifestRequest& request_;
  const WalkPlan& plan_;
  const bool planned_;
  const StreamArenaPlan& arena_;
  ArenaAddresses addresses_;
  int32_t next_copy_group_ = 0;
  FlatResourcePlan out_;
};

}  // namespace

FlatResourcePlan flatten_resource_plan(const ResourceManifest& manifest, const WalkResult& walk_result,
                                       const ManifestRequest& req, uint64_t max_workspace_bytes,
                                       const std::unordered_map<uint64_t, uint64_t>* max_object_bytes,
                                       const WalkPlan* walk_plan, const StreamArenaPlan* arena_plan,
                                       const PoolLayout* active_layout, const PoolLayout* decode_layout,
                                       bool emit_promotions) {
  const WalkPlan floor = walk_plan ? WalkPlan{} : floor_plan(manifest);
  const WalkPlan& plan = walk_plan ? *walk_plan : floor;
  StreamArenaPlan own_arena;
  if (!arena_plan) {
    StreamArenaOptions options;
    options.include_workspace = req.phase != ManifestPhase::decode;
    own_arena = plan_stream_arena(manifest, plan, walk_result, options);
    arena_plan = &own_arena;
  }
  Flattener flat(manifest, walk_result, req, plan, walk_plan != nullptr, *arena_plan);
  flat.add_objects(max_object_bytes);
  flat.add_steps();
  flat.write_header(max_workspace_bytes);
  flat.add_resident_slots(active_layout, decode_layout);
  if (req.phase == ManifestPhase::prefill && decode_layout && decode_layout->valid && !decode_layout->slots.empty()) {
    flat.add_clobbers(*decode_layout, emit_promotions);
  }
  return flat.take();
}

}  // namespace flyx::plan
