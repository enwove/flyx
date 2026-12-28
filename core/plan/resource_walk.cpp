// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/plan/resource_walk.h"

#include <algorithm>
#include <map>
#include <span>
#include <tuple>
#include <unordered_map>
#include <utility>

#include "core/plan/manifest_objects.h"
#include "core/plan/piece_runs.h"
#include "core/plan/pool_layout.h"
#include "core/plan/stage_ring.h"
#include "core/plan/stream_arena.h"
#include "core/plan/walk_device.h"
#include "core/plan/walk_host.h"
#include "core/plan/walk_index.h"

namespace flyx::plan {
namespace {

using interfaces::Access;
using interfaces::ObjectKind;
using interfaces::ResourceManifest;
using interfaces::ResourceObject;

WalkResult invalid(const char* why) {
  WalkResult r;
  r.valid = false;
  r.error = why;
  return r;
}

// Why this placement cannot be walked, or nullptr.
const char* refusal(const WalkIndex& index, const WalkPlan& plan, const WalkOptions& options) {
  const size_t n = index.manifest().objects.size();
  const auto misfit = [n](const auto& per_object) { return !per_object.empty() && per_object.size() != n; };
  if (plan.keep.size() != n) return "the plan has no placement for some object";
  if (misfit(plan.hold_between_uses)) return "hold_between_uses does not match the objects";
  if (plan.pull_ahead < 1) return "pull_ahead must be at least 1";
  if (plan.stage_ahead < 0) return "stage_ahead must be at least 0 (0 = pull_ahead)";
  if (misfit(plan.host_pageable)) return "host_pageable does not match the objects";
  if (misfit(plan.host_file_backed)) return "host_file_backed does not match the objects";
  if (misfit(plan.moves_off_device_in_other_phase)) return "moves_off_device_in_other_phase does not match the objects";
  if (misfit(plan.ownership)) return "ownership does not match the objects";
  if (misfit(plan.host_tier)) return "host_tier does not match the objects";
  if (options.stage_bw_bytes_per_ms < 0.0) {
    return "stage bandwidth must be positive when given (measured, never hard-coded)";
  }
  if (options.vmm.has_value() && !options.vmm->valid()) {
    return "VMM cost model requires positive granule_bytes and per-granule timings";
  }
  return index.error();
}

// Places every object's pieces on the steps, then measures what the steps hold: on the host (HostCopies), in the
// arena (measure_stream_arena) and in the pool (core/plan/walk_device.h).
class Walker {
 public:
  Walker(const WalkIndex& index, const WalkPlan& plan, const WalkOptions& options)
      : index_(index), m_(index.manifest()), plan_(plan), options_(options), host_(index, plan, options) {
    r_.steps.resize(m_.steps.size());
    for (Held* h : {&lent_, &streamed_, &prefetched_}) h->change.resize(m_.steps.size() + 1, 0);
  }

  WalkResult run() {
    // State the session holds in its own memory is no part of any plan, whatever its Keep: the sequence's allocation
    // keeps it at fixed addresses and seq_size prices it, so nothing here pulls, writes back, maps, packs or holds it,
    // in a prompt's plan as in a round's.
    const auto each_planned = [&](auto place) {
      for (const ResourceObject& o : m_.objects) {
        if (!held_by_session(o.kind, o.owner.kind)) place(o);
      }
    };
    each_planned([&](const ResourceObject& o) { place_for_the_pass(o); });
    each_planned([&](const ResourceObject& o) { place_uses(o); });

    r_.stage_ring_floor_bytes = options_.stage_ring_floor_bytes;
    r_.stage_ring_bytes = kept_stage_ring_bytes(
        compute_stage_ring_bytes(m_, r_, plan_.pull_ahead, largest_staged_), options_.stage_ring_floor_bytes);
    host_.measure(r_);
    sum_steps();
    if (!size_arena()) return invalid("the walk's streamed pieces do not pair into a transient arena");
    measure_arena_live(options_, r_);
    measure_held(index_, plan_, options_, r_);
    price_mapping(index_, plan_, options_, r_);
    return std::move(r_);
  }

 private:
  // The bytes one placement holds over ranges of steps, as what comes and goes at each step.
  struct Held {
    Keep how;
    bool prefetch;
    std::vector<int64_t> change;
  };

  void hold(Held& held, const Piece& p, int first, int last) {
    held.change[size_t(first)] += int64_t(p.bytes);
    held.change[size_t(last) + 1] -= int64_t(p.bytes);
    list_live(p, held.how, held.prefetch, first, last);
  }

  void list_live(const Piece& p, Keep how, bool prefetch, int first, int last) {
    if (!options_.detail) return;
    const ResourceObject& o = m_.objects[size_t(p.object)];
    for (int s = first; s <= last; ++s) {
      r_.steps[size_t(s)].live.push_back({p.object, p.slice, o.kind, o.owner, how, prefetch, p.bytes});
    }
  }

  // What an object takes for the whole pass, whatever uses it.
  void place_for_the_pass(const ResourceObject& o) {
    const size_t id = size_t(o.id);
    switch (plan_.keep[id]) {
      case Keep::resident: {
        const uint64_t bytes = index_.partial_state(id) ? add_touched_spans(o) : o.bytes;
        r_.resident_bytes += bytes;
        list_live({o.id, 0, bytes, 0}, Keep::resident, false, 0, int(r_.steps.size()) - 1);
        // True single-copy ownership: a Keep::resident object with OwnershipPolicy::single_copy occupies 0 bytes in
        // host RAM during this phase (moved back to host via D2H only on phase-boundary eviction). Legacy double-copy
        // plans without OwnershipPolicy::single_copy still charge moves_off_device_in_other_phase.
        const bool single_copy = !plan_.ownership.empty() && plan_.ownership[id] == OwnershipPolicy::single_copy;
        const bool moves = !plan_.moves_off_device_in_other_phase.empty() && plan_.moves_off_device_in_other_phase[id];
        if (moves && !single_copy) {
          host_.need(id);
          r_.other_phase_host_bytes += bytes;
        }
        break;
      }
      case Keep::host_read:
        host_.need(id);
        if (index_.partial_state(id)) add_touched_spans(o);
        break;
      case Keep::streamed:
        // A weight the pass keeps off the device lives in its host copy for the whole pass, whether a step pulls it or
        // none does (a drafter part a prompt never reads, moved off the device for the prompt's arena).
        if (is_weight_object_kind(o.kind)) host_.need(id);
        break;
      case Keep::lent:
        break;
    }
  }

  // Lists the part of a state object the steps touch, all it commits; returns its bytes.
  uint64_t add_touched_spans(const ResourceObject& o) {
    uint64_t bytes = 0;
    for (const ByteSpan& s : index_.state_spans(size_t(o.id))) {
      r_.resident_spans.push_back({o.id, 0, s.second - s.first, s.first});
      bytes += s.second - s.first;
    }
    return bytes;
  }

  void place_uses(const ResourceObject& o) {
    if (index_.whole_weight(size_t(o.id))) {
      place_whole_weight(o);
    } else {
      for (const PieceUses& p : index_.pieces(size_t(o.id))) place_piece(o, p.slice, p.uses);
    }
  }

  void place_piece(const ResourceObject& o, int slice, std::span<const PieceUse> uses) {
    const size_t id = size_t(o.id);
    host_.used(id, uses.front().step, uses.back().step);
    switch (plan_.keep[id]) {
      case Keep::resident:
        break;
      case Keep::host_read:
        for (const PieceUse& u : uses) read_in_place(o, u.step, u.in_place ? u.in_place : u.bytes());
        break;
      case Keep::lent: {
        ByteSpan read{uses.front().read_begin, uses.front().read_end};
        for (const PieceUse& u : uses) {
          if (u.read_end == u.read_begin) continue;
          read = read.first == read.second
                     ? ByteSpan{u.read_begin, u.read_end}
                     : ByteSpan{std::min(read.first, u.read_begin), std::max(read.second, u.read_end)};
        }
        lend({o.id, slice, read.second - read.first, read.first}, uses.front().step, uses.back().step);
        break;
      }
      case Keep::streamed: {
        const PieceRuns runs = plan_piece_runs(o, uses, held_between_uses(id), plan_.pull_ahead);
        int written_back = -1;
        for (const PieceRun& run : runs.runs) {
          stream(o.id, slice, run, written_back);
          if (run.writes_back) written_back = run.last;
        }
        host_.holds(id, runs.host_valid);
        for (size_t i = 1; i < uses.size(); ++i) {
          const PieceUse &a = uses[i - 1], &b = uses[i];
          if (b.step == a.step + 1) continue;
          const bool read_again = (b.access & uint8_t(Access::read)) != 0;
          add_gap({o.id, slice, std::max(a.bytes(), b.bytes()), std::min(a.read_begin, b.read_begin)}, a.step, b.step,
                  read_again ? b.bytes() : 0, a.write_bytes());
        }
        break;
      }
    }
  }

  // A whole weight is placed from its visits alone: what place_piece makes of uses that each read [0, bytes).
  void place_whole_weight(const ResourceObject& o) {
    const size_t id = size_t(o.id);
    const std::span<const int> visits = index_.timeline().uses(o.id);
    switch (plan_.keep[id]) {
      case Keep::resident:
        break;
      case Keep::host_read: {
        const std::span<const uint64_t> in_place = index_.whole_in_place(id);
        for (size_t i = 0; i < visits.size(); ++i) read_in_place(o, visits[i], in_place[i] ? in_place[i] : o.bytes);
        break;
      }
      case Keep::lent:
        lend({o.id, 0, o.bytes, 0}, visits.front(), visits.back());
        break;
      case Keep::streamed: {
        PieceRun& run = whole_run_;
        run.first = visits.front();
        run.bytes = o.bytes;
        run.pulls.clear();
        add_span(run.pulls, 0, o.bytes);
        const auto stay_until = [&](int last) {
          run.last = last;
          stream(o.id, 0, run, -1);
        };
        for (size_t i = 1; i < visits.size(); ++i) {
          const int from = visits[i - 1], to = visits[i];
          if (to == from + 1) continue;
          add_gap({o.id, 0, o.bytes, 0}, from, to, o.bytes, 0);
          // A new pull may only issue after the preceding binding is released.
          if (held_between_uses(id) || to - plan_.pull_ahead <= from) continue;
          stay_until(from);
          run.first = to;
        }
        stay_until(visits.back());
        break;
      }
    }
  }

  bool held_between_uses(size_t id) const {
    return !plan_.hold_between_uses.empty() && plan_.hold_between_uses[id] != 0;
  }

  void read_in_place(const ResourceObject& o, int step, uint64_t bytes) {
    StepWalk& w = r_.steps[size_t(step)];
    w.host_read_bytes += bytes;
    if (o.kind == ObjectKind::expert_group) w.host_read_expert_bytes += bytes;
    r_.host_read_total += bytes;
  }

  void lend(const Piece& p, int first, int last) {
    hold(lent_, p, first, last);
    r_.steps[size_t(first)].allocate.push_back(p);
    r_.steps[size_t(last)].release.push_back(p);
  }

  // One stay of a streamed piece.  `written_back`: the last step an earlier stay of it wrote back after, or -1.
  void stream(int object, int slice, const PieceRun& run, int written_back) {
    const auto piece = [&](const ByteSpan& s) { return Piece{object, slice, s.second - s.first, s.first}; };
    StepWalk& last = r_.steps[size_t(run.last)];
    hold(streamed_, {object, slice, run.bytes, run.begin}, run.first, run.last);
    for (int s = run.first; run.padding > 0 && s <= run.last; ++s) {
      r_.steps[size_t(s)].streamed_padding_bytes += run.padding;
    }
    for (const ByteSpan& s : run.pulls) pull(piece(s), run.first, written_back);
    for (const ByteSpan& s : run.allocates) r_.steps[size_t(run.first)].allocate.push_back(piece(s));
    // Each interval mapped is released by itself, so that the counts balance on a granule a pull and an allocation
    // share.
    for (const ByteSpan& s : run.pulls) last.release.push_back(piece(s));
    for (const ByteSpan& s : run.allocates) last.release.push_back(piece(s));
    if (run.pulls.empty() && run.allocates.empty()) last.release.push_back({object, slice, run.bytes, run.begin});
    if (!run.writes_back) return;
    host_.written_back(size_t(object), run.last);
    for (const ByteSpan& s : run.write_backs) {
      last.write_back.push_back(piece(s));
      last.d2h_after += s.second - s.first;
      r_.d2h_total += s.second - s.first;
    }
  }

  // Copies `p` in for `step`: issued pull_ahead steps before it, or before the pass, and on the device from then.
  void pull(const Piece& p, int step, int written_back) {
    host_.pulled(size_t(p.object), step);
    r_.steps[size_t(step)].h2d_before += p.bytes;
    r_.h2d_total += p.bytes;
    const int issue = step - plan_.pull_ahead;
    if (host_.pageable(size_t(p.object))) stage(p, issue, written_back);
    (issue < 0 ? r_.pull_before_first : r_.steps[size_t(issue)].pull_for_next).push_back(p);
    if (step > 0) hold(prefetched_, p, std::max(issue, 0), step - 1);
  }

  // A pageable piece is copied into the pinned ring stage_ahead steps before its pull is issued (before the pass when
  // there is no earlier step, however deep); the pull then reads the ring slot, never pageable memory.  Bytes an
  // earlier run wrote back may not be staged before that write-back step has ended (staging snapshots pageable host
  // memory), so then the step after it is the earliest; it can be the pull's own.  The ring is sized from the lists,
  // so the later stage is accounted there.
  void stage(const Piece& p, int issue, int written_back) {
    // 64-bit: a legal stage depth goes up to INT_MAX while `issue` goes down to 1 - INT_MAX.
    int64_t at = int64_t(issue) - (plan_.stage_ahead > 0 ? plan_.stage_ahead : plan_.pull_ahead);
    if (written_back >= 0) at = std::max(at, int64_t(written_back) + 1);
    (at < 0 ? r_.stage_before_first : r_.steps[size_t(at)].stage).push_back(p);
    const double ms = options_.stage_bw_bytes_per_ms > 0.0 ? double(p.bytes) / options_.stage_bw_bytes_per_ms : 0.0;
    r_.steps[size_t(std::max<int64_t>(at, 0))].stage_ms += ms;
    r_.stage_ms_total += ms;
    largest_staged_ = std::max(largest_staged_, p.bytes);
  }

  // A stretch of steps that do not use a streamed piece between two that do, priced both ways.
  void add_gap(const Piece& p, int from, int to, uint64_t repull_h2d, uint64_t repull_d2h) {
    r_.gaps.push_back({p, from, to, p.bytes * uint64_t(to - from - 1), repull_h2d, repull_d2h});
  }

  // Each step's logical bytes, which the arena's sizing reads.
  void sum_steps() {
    int64_t lent = 0, streamed = 0, prefetched = 0;
    for (size_t s = 0; s < r_.steps.size(); ++s) {
      StepWalk& w = r_.steps[s];
      w.resident_bytes = r_.resident_bytes;
      w.lent_bytes = uint64_t(lent += lent_.change[s]);
      w.streamed_bytes = uint64_t(streamed += streamed_.change[s]);
      w.prefetch_bytes = uint64_t(prefetched += prefetched_.change[s]);
      w.workspace_bytes = m_.steps[s].workspace_bytes();
      if (options_.detail && w.workspace_bytes > 0) {
        LiveItem workspace;
        workspace.how = Keep::lent;
        workspace.bytes = w.workspace_bytes;
        w.live.push_back(workspace);
      }
      w.live_bytes = w.resident_bytes + w.lent_bytes + w.streamed_bytes + w.prefetch_bytes + w.workspace_bytes;
      if (w.live_bytes > r_.peak_bytes || r_.peak_step < 0) {
        r_.peak_bytes = w.live_bytes;
        r_.peak_step = int(s);
      }
    }
  }

  // Sizes the single pre-mapped transient arena holding active Keep::streamed lifetimes plus (when enabled) per-step
  // workspace [s, s] lifetimes (DESIGN_paged-inkling.md §12.2). Packing workspace into the same arena prevents
  // holding max_s(streamed_s) + max_s(workspace_s) when their peaks occur on different steps.
  bool size_arena() {
    StreamArenaOptions arena_options;
    arena_options.object_kind_mask = options_.stream_arena_kind_mask;
    arena_options.include_workspace = options_.include_workspace_in_arena;
    arena_options.include_lent = options_.include_lent_in_arena;
    arena_options.optimize_wb_overlap = false;
    arena_options.carried_prefill_bytes = options_.carried_prefill_bytes;
    const StreamArenaSize arena = measure_stream_arena(m_, plan_, r_, arena_options);
    // An empty or fully filtered arena is a valid 0-byte plan.  On the inputs refusal() lets through, the packing fails
    // only when the walk's own piece lists break their open/release pairing; such a walk has no arena size, so it is
    // refused rather than priced as a 0-byte arena that every device budget would accept.
    if (!arena.valid) return false;
    r_.stream_arena_bytes = arena.arena_bytes;
    r_.carried_prefill_bytes = ceil_granules(options_.carried_prefill_bytes, kStreamArenaAlignBytes) *
                               kStreamArenaAlignBytes;
    r_.peak_streamed_bytes = arena.peak_streamed_bytes;
    r_.peak_transient_bytes = arena.peak_transient_bytes;
    r_.arena_packing_waste_bytes = arena.arena_bytes - std::min(arena.arena_bytes, arena.peak_transient_bytes);
    return true;
  }

  const WalkIndex& index_;
  const ResourceManifest& m_;
  const WalkPlan& plan_;
  const WalkOptions& options_;
  WalkResult r_;
  HostCopies host_;
  Held lent_{Keep::lent, false, {}}, streamed_{Keep::streamed, false, {}}, prefetched_{Keep::streamed, true, {}};
  uint64_t largest_staged_ = 0;
  PieceRun whole_run_;  // place_whole_weight's, kept for its lists' memory
};

}  // namespace

WalkResult walk(const ResourceManifest& m, const WalkPlan& plan, const WalkOptions& options) {
  return walk(WalkIndex(m), plan, options);
}

WalkResult walk(const WalkIndex& index, const WalkPlan& plan, const WalkOptions& options) {
  if (const char* why = refusal(index, plan, options)) return invalid(why);
  return Walker(index, plan, options).run();
}

WalkPlan floor_plan(const ResourceManifest& m) {
  WalkPlan p;
  p.keep.resize(m.objects.size(), Keep::streamed);
  for (size_t i = 0; i < m.objects.size(); ++i) {
    switch (m.objects[i].kind) {
      case ObjectKind::graph:
        p.keep[i] = Keep::resident;  // CUDA graphs exist only on device
        break;
      case ObjectKind::staging:
        p.keep[i] = Keep::lent;  // mover scratch exists only on device while active
        break;
      default:
        p.keep[i] = always_resident(m.objects[i].kind, m.objects[i].owner.kind) ? Keep::resident : Keep::streamed;
        break;
    }
  }
  return p;
}

bool rounds_share_launch(const WalkPlan& wp, const WalkResult& wr) {
  if (wr.pageable_stage_bytes > 0) return false;
  for (size_t id = 0; id < wp.keep.size(); ++id) {
    if (wp.keep[id] == Keep::streamed) return false;
    if (wp.keep[id] == Keep::host_read && id < wp.compute_target.size() &&
        wp.compute_target[id] == FLYX_RES_COMPUTE_CPU)
      return false;
  }
  return true;
}

uint32_t round_graph_bits(const ResourceManifest& manifest, const WalkPlan& wp, const WalkResult& wr) {
  (void)manifest;
  if (wr.pageable_stage_bytes > 0 || wp.disable_own_graphs) return 0;
  return FLYX_ROUND_GRAPHS_OWN | (rounds_share_launch(wp, wr) ? FLYX_ROUND_GRAPHS_BATCH : 0u);
}

FlatResourcePlan flatten_resource_plan(const ResourceManifest& manifest, const WalkResult& walk_result,
                                       const interfaces::ManifestRequest& req, uint64_t max_workspace_bytes,
                                       const std::unordered_map<uint64_t, uint64_t>* max_object_bytes,
                                       const WalkPlan* walk_plan, const StreamArenaPlan* arena_plan,
                                       const PoolLayout* active_layout, const PoolLayout* decode_layout,
                                       bool emit_promotions) {
  const WalkPlan default_wp = walk_plan ? WalkPlan{} : floor_plan(manifest);
  const WalkPlan& wp = walk_plan ? *walk_plan : default_wp;
  StreamArenaPlan computed_arena;
  const StreamArenaPlan* arena = arena_plan;
  if (!arena) {
    StreamArenaOptions default_aopt;
    default_aopt.include_workspace = (req.phase != interfaces::ManifestPhase::decode);
    computed_arena = plan_stream_arena(manifest, wp, walk_result, default_aopt);
    arena = &computed_arena;
  }

  auto keep_to_abi = [](Keep k) -> int32_t {
    switch (k) {
      case Keep::resident: return FLYX_RES_KEEP_RESIDENT;
      case Keep::streamed: return FLYX_RES_KEEP_STREAMED;
      case Keep::lent: return FLYX_RES_KEEP_LENT;
      case Keep::host_read: return FLYX_RES_KEEP_HOST_READ;
    }
    return FLYX_RES_KEEP_STREAMED;
  };

  FlatResourcePlan out;
  out.objects.reserve(manifest.objects.size());
  size_t name_bytes = 0;
  for (const auto& o : manifest.objects) name_bytes += o.name.size() + 1;
  out.names.reserve(manifest.objects.size(), name_bytes);
  for (size_t i = 0; i < manifest.objects.size(); ++i) {
    const auto& o = manifest.objects[i];
    const uint64_t key = unscoped_object_key_of(o);
    uint64_t max_b = o.bytes;
    if (max_object_bytes) {
      const auto it = max_object_bytes->find(key);
      if (it != max_object_bytes->end() && it->second > max_b) max_b = it->second;
    }
    // State the session holds is lent with nothing to lend: the walk gave it no piece, and a slot or a host copy would
    // be memory the sequence already holds.
    const Keep k = held_by_session(o.kind, o.owner.kind) ? Keep::lent
                   : (o.id >= 0 && size_t(o.id) < wp.keep.size()) ? wp.keep[size_t(o.id)]
                                                                   : Keep::streamed;
    flyx_res_object fo{};
    fo.id = o.id;
    fo.kind = int32_t(o.kind);
    fo.owner_kind = int32_t(o.owner.kind);
    fo.owner_index = o.owner.index;
    fo.part = o.part;
    fo.slices = o.slices;
    fo.persistent = o.persistent ? 1 : 0;
    fo.resident = (walk_plan && k == Keep::resident) ? 1 : 0;
    const bool single_copy =
        walk_plan && o.id >= 0 && size_t(o.id) < walk_plan->ownership.size() &&
        walk_plan->ownership[size_t(o.id)] == OwnershipPolicy::single_copy;
    fo.release_source_on_move = single_copy ? 1u : 0u;
    if (walk_plan && o.id >= 0 && size_t(o.id) < walk_plan->host_tier.size()) {
      fo.host_tier = int32_t(walk_plan->host_tier[size_t(o.id)]);
    } else if (k == Keep::resident && single_copy) {
      fo.host_tier = FLYX_RES_HOST_NONE;
    } else if (walk_plan && o.id >= 0 && size_t(o.id) < walk_plan->host_pageable.size()) {
      fo.host_tier = walk_plan->host_pageable[size_t(o.id)] != 0 ? FLYX_RES_HOST_PAGEABLE : FLYX_RES_HOST_PINNED;
    } else {
      fo.host_tier = FLYX_RES_HOST_UNSPECIFIED;
    }
    fo.keep = keep_to_abi(k);
    if (walk_plan && o.id >= 0 && size_t(o.id) < walk_plan->compute_target.size()) {
      fo.compute_target = int32_t(walk_plan->compute_target[size_t(o.id)]);
    } else {
      fo.compute_target = (k == Keep::host_read) ? FLYX_RES_COMPUTE_GPU_HOST_READ : FLYX_RES_COMPUTE_GPU;
    }
    fo.key = key;
    fo.bytes = o.bytes;
    fo.max_bytes = max_b;
    out.names.emplace_back(o.name);
    fo.expert_first = o.expert_first;
    fo.expert_count = o.expert_count;
    out.objects.push_back(fo);
  }

  // Index StreamArenaPlan lifetimes for O(log N) lookup of allocate, release, and write-back arena offsets.
  // Index lifetimes once in acquire order. Whole weights usually have one lifetime.
  // Repeated pieces consume independent allocation/release FIFOs, including equal slices.
  struct Link {
    int next;
    bool allocated, released;
  };
  std::vector<int> head(manifest.objects.size(), -1);
  std::vector<Link> links;
  if (arena && arena->valid) {
    links.resize(arena->lifetimes.size());
    for (size_t i = links.size(); i-- > 0;) {
      const auto& lt = arena->lifetimes[i];
      if (size_t(lt.object) >= head.size()) continue;
      auto& first = head[size_t(lt.object)];
      links[i] = {first, lt.from_pull, false};
      first = int(i);
    }
  }
  auto pop_offset = [&](bool release, int step, const Piece& p) -> uint64_t {
    if (size_t(p.object) >= head.size()) return FLYX_RES_NO_ARENA_OFFSET;
    for (int i = head[size_t(p.object)]; i >= 0; i = links[size_t(i)].next) {
      auto& link = links[size_t(i)];
      bool& used = release ? link.released : link.allocated;
      const auto& lt = arena->lifetimes[size_t(i)];
      if (used || step != (release ? lt.release_step : lt.acquire_step) || p.slice != lt.slice ||
          p.offset != lt.piece_offset || p.bytes != lt.bytes) continue;
      used = true;
      return lt.arena_offset;
    }
    return FLYX_RES_NO_ARENA_OFFSET;
  };

  auto find_wb_offset = [&](int step, const Piece& p) -> uint64_t {
    if (!arena || !arena->valid || p.object < 0 || size_t(p.object) >= head.size() || p.bytes == 0)
      return FLYX_RES_NO_ARENA_OFFSET;
    for (int lid = head[size_t(p.object)]; lid >= 0; lid = links[size_t(lid)].next) {
      const StreamLifetime& lt = arena->lifetimes[size_t(lid)];
      if (lt.slice == p.slice && lt.first_live_step <= step && step <= lt.release_step &&
          p.offset >= lt.piece_offset && p.offset < lt.piece_offset + lt.bytes) {
        return lt.arena_offset + (p.offset - lt.piece_offset);
      }
    }
    return FLYX_RES_NO_ARENA_OFFSET;
  };

  auto make_plain_piece = [](const Piece& p, uint64_t arena_off = FLYX_RES_NO_ARENA_OFFSET, int32_t cg = -1) {
    flyx_res_piece fp{};
    fp.object = p.object;
    fp.slice = p.slice;
    fp.bytes = p.bytes;
    fp.offset = p.offset;
    fp.arena_offset = arena_off;
    fp.copy_group = cg;
    return fp;
  };

  // Emit pull lists in CoalescedCopy order (so consecutive members share a copy_group and sit back-to-back in the
  // arena), appending any pull piece excluded by object_kind_mask with FLYX_RES_NO_ARENA_OFFSET.
  int32_t next_copy_group = 0;
  auto emit_pull_list = [&](const std::vector<Piece>& raw_pulls, const std::vector<CoalescedCopy>* copies,
                            std::vector<flyx_res_piece>* dst) {
    using PullMultisetKey = std::tuple<int, int, uint64_t, uint64_t>;
    std::map<PullMultisetKey, uint32_t> covered;
    if (arena && arena->valid && copies) {
      for (const CoalescedCopy& c : *copies) {
        const int32_t cg = next_copy_group++;
        for (int lid : c.lifetime_ids) {
          const StreamLifetime& lt = arena->lifetimes[size_t(lid)];
          flyx_res_piece fp{};
          fp.object = lt.object;
          fp.slice = lt.slice;
          fp.bytes = lt.bytes;
          fp.offset = lt.piece_offset;
          fp.arena_offset = lt.arena_offset;
          fp.copy_group = cg;
          dst->push_back(fp);
          covered[{lt.object, lt.slice, lt.piece_offset, lt.bytes}] += 1;
        }
      }
    }
    for (const Piece& p : raw_pulls) {
      auto it = covered.find({p.object, p.slice, p.offset, p.bytes});
      if (it != covered.end() && it->second > 0) {
        it->second -= 1;
        continue;
      }
      dst->push_back(make_plain_piece(p));
    }
  };

  emit_pull_list(walk_result.pull_before_first,
                 (arena && arena->valid) ? &arena->pull_before_first_copies : nullptr, &out.pull_before_first);

  uint64_t max_ws = max_workspace_bytes;
  out.steps.reserve(manifest.steps.size());
  for (size_t i = 0; i < manifest.steps.size(); ++i) {
    const auto& st = manifest.steps[i];
    flyx_res_step fs{};
    fs.kind = int32_t(st.kind);
    fs.visit = st.visit;
    fs.physical_layer = st.physical_layer;
    fs.chunk = st.chunk;
    fs.slice = st.slice;
    fs.rows = st.rows;
    fs.workspace_bytes = st.workspace_bytes();
    fs.workspace_carry_bytes = st.workspace_carry_bytes;
    fs.workspace_arena_offset = (arena && arena->valid && i < arena->step_workspace_offsets.size())
                                    ? arena->step_workspace_offsets[i]
                                    : FLYX_RES_NO_ARENA_OFFSET;
    if (fs.workspace_bytes > max_ws) max_ws = fs.workspace_bytes;
    if (i < walk_result.steps.size()) {
      const auto& ws = walk_result.steps[i];
      fs.pull_offset = uint32_t(out.pieces.size());
      const std::vector<CoalescedCopy>* step_copies =
          (arena && arena->valid && i < arena->step_pull_copies.size()) ? &arena->step_pull_copies[i] : nullptr;
      emit_pull_list(ws.pull_for_next, step_copies, &out.pieces);
      fs.pull_count = uint32_t(out.pieces.size()) - fs.pull_offset;

      fs.alloc_offset = uint32_t(out.pieces.size());
      fs.alloc_count = uint32_t(ws.allocate.size());
      for (const Piece& p : ws.allocate) {
        out.pieces.push_back(make_plain_piece(p, pop_offset(false, int(i), p)));
      }

      fs.write_back_offset = uint32_t(out.pieces.size());
      fs.write_back_count = uint32_t(ws.write_back.size());
      for (const Piece& p : ws.write_back) {
        out.pieces.push_back(make_plain_piece(p, find_wb_offset(int(i), p)));
      }

      fs.release_offset = uint32_t(out.pieces.size());
      fs.release_count = uint32_t(ws.release.size());
      for (const Piece& p : ws.release) {
        out.pieces.push_back(make_plain_piece(p, pop_offset(true, int(i), p)));
      }

      fs.host_release_offset = uint32_t(out.pieces.size());
      fs.host_release_count = uint32_t(ws.release_host.size());
      for (const Piece& p : ws.release_host) out.pieces.push_back(make_plain_piece(p));

      fs.stage_offset = uint32_t(out.pieces.size());
      fs.stage_count = uint32_t(ws.stage.size());
      for (const Piece& p : ws.stage) out.pieces.push_back(make_plain_piece(p));
    }
    out.steps.push_back(fs);
  }
  out.is_decode = (req.phase == interfaces::ManifestPhase::decode);
  out.header.struct_size = uint32_t(sizeof(flyx_res_pass_plan));
  out.header.round_graphs = out.is_decode ? round_graph_bits(manifest, wp, walk_result) : 0u;
  out.header.session_id = req.session_id;
  out.header.rows = req.rows;
  out.header.pass_rows = req.pass_rows;
  out.header.sub_rows = req.sub_rows;
  out.header.order = req.order == interfaces::ManifestOrder::layer_by_layer ? 1 : 0;
  out.header.pull_ahead = walk_plan ? walk_plan->pull_ahead : 0;
  out.header.stage_ahead = walk_plan ? walk_plan->stage_ahead : 0;
  out.header.max_workspace_bytes = max_ws;
  out.header.held_peak_bytes = walk_result.held_peak_bytes;
  out.header.pinned_peak_bytes = walk_result.host_peak_bytes;
  out.header.pageable_peak_bytes = walk_result.host_pageable_peak_bytes;
  out.header.stage_ring_bytes = walk_result.stage_ring_bytes;
  out.header.stream_arena_bytes = (arena && arena->valid) ? arena->arena_bytes : 0;
  out.header.stream_arena_offset = (arena && arena->valid) ? arena->pool_offset : 0;
  out.header.stream_arena_align = (arena && arena->valid) ? arena->alignment_bytes : kStreamArenaAlignBytes;
  out.header.carried_prefill_bytes =
      (arena && arena->valid) ? arena->carried_prefill_bytes : walk_result.carried_prefill_bytes;
  out.header.device_budget_bytes = 0;
  out.header.out_vmm_cost = nullptr;
  out.header.out_active_classes_mask = nullptr;
  out.header.out_object_host_tier = nullptr;
  for (const auto& p : walk_result.stage_before_first) {
    out.stage_before_first.push_back(make_plain_piece(p));
  }
  for (const auto& p : walk_result.resident_spans) {
    out.resident_spans.push_back(make_plain_piece(p));
  }
  out.cold_splits = wp.cold_splits;

  // Emit core-owned resident slot assignments (fixed-VA markers + 256B-aligned pool slots).
  PoolLayout derived_layout;
  const PoolLayout* lay = (active_layout && active_layout->valid) ? active_layout : nullptr;
  if (!lay) {
    PoolLayoutRequest lreq;
    lreq.fixed_va.assign(manifest.objects.size(), 0);
    for (size_t i = 0; i < out.objects.size(); ++i) {
      const flyx_res_object& fo = out.objects[i];
      if (fo.resident == 0 || fo.bytes == 0) continue;
      lreq.objects.push_back(int(i));
      if (!is_weight_object_kind(static_cast<ObjectKind>(fo.kind))) lreq.fixed_va[i] = 1;
    }
    if (!lreq.objects.empty()) {
      derived_layout = (req.phase == interfaces::ManifestPhase::prefill)
                           ? build_prefill_resident_slots(manifest, lreq, out.header.stream_arena_bytes, decode_layout)
                           : build_pool_layout(manifest, lreq);
      if (derived_layout.valid) lay = &derived_layout;
    }
  }
  if (lay) {
    out.resident_slots.reserve(lay->fixed_objects.size() + lay->slots.size());
    for (int oid : lay->fixed_objects) {
      if (oid < 0 || size_t(oid) >= out.objects.size() || out.objects[size_t(oid)].bytes == 0) continue;
      flyx_res_slot rs{};
      rs.object = oid;
      rs.flags = 0u;
      rs.pool_offset = FLYX_RES_FIXED_VA;
      rs.bytes = out.objects[size_t(oid)].bytes;
      out.resident_slots.push_back(rs);
    }
    for (const PoolSlotLayout& s : lay->slots) {
      if (s.object_id < 0 || size_t(s.object_id) >= out.objects.size() || s.bytes == 0) continue;
      flyx_res_slot rs{};
      rs.object = s.object_id;
      const bool dual = s.dual_copy ||
                        (walk_plan && size_t(s.object_id) < walk_plan->ownership.size() &&
                         walk_plan->ownership[size_t(s.object_id)] == OwnershipPolicy::keep_host_for_streaming);
      rs.flags = dual ? FLYX_RES_SLOT_DUAL_COPY : 0u;
      rs.pool_offset = s.offset;
      rs.bytes = s.bytes;
      out.resident_slots.push_back(rs);
    }
  }

  // Emit the prefill clobber list and final-pass in-place promotion flags against `decode_layout`.
  if (req.phase == interfaces::ManifestPhase::prefill && decode_layout && decode_layout->valid &&
      !decode_layout->slots.empty()) {
    std::vector<StepArenaWrite> writes;
    if (out.header.carried_prefill_bytes > 0) {
      writes.push_back({0, out.header.stream_arena_offset,
                        out.header.stream_arena_offset + out.header.carried_prefill_bytes, -1});
    }
    // Every resident slot above names an object of out.objects.
    const std::vector<const PoolSlotLayout*> decode_slot = slots_by_object(*decode_layout, out.objects.size());
    for (const flyx_res_slot& rs : out.resident_slots) {
      if (rs.pool_offset == FLYX_RES_FIXED_VA || rs.bytes == 0) continue;
      const PoolSlotLayout* ds = decode_slot[size_t(rs.object)];
      if (ds && ds->offset == rs.pool_offset && ds->bytes == rs.bytes) continue;  // in-place survivor
      writes.push_back({0, rs.pool_offset, rs.pool_offset + rs.bytes, rs.object});
    }
    for (const flyx_res_piece& fp : out.pull_before_first) {
      if (fp.bytes > 0 && fp.arena_offset != FLYX_RES_NO_ARENA_OFFSET) {
        writes.push_back({0, fp.arena_offset, fp.arena_offset + fp.bytes, fp.object});
      }
    }
    for (size_t si = 0; si < out.steps.size(); ++si) {
      const flyx_res_step& st = out.steps[si];
      if (st.workspace_bytes > 0 && st.workspace_arena_offset != FLYX_RES_NO_ARENA_OFFSET) {
        writes.push_back({int(si), st.workspace_arena_offset, st.workspace_arena_offset + st.workspace_bytes, -1});
      }
      for (uint32_t k = 0; k < st.alloc_count; ++k) {
        const flyx_res_piece& fp = out.pieces[st.alloc_offset + k];
        if (fp.bytes > 0 && fp.arena_offset != FLYX_RES_NO_ARENA_OFFSET) {
          writes.push_back({int(si), fp.arena_offset, fp.arena_offset + fp.bytes, fp.object});
        }
      }
      for (uint32_t k = 0; k < st.pull_count; ++k) {
        const flyx_res_piece& fp = out.pieces[st.pull_offset + k];
        if (fp.bytes > 0 && fp.arena_offset != FLYX_RES_NO_ARENA_OFFSET) {
          writes.push_back({int(si), fp.arena_offset, fp.arena_offset + fp.bytes, fp.object});
        }
      }
    }
    const std::vector<int> clobbered = clobber_list(*decode_layout, writes);
    out.clobbers.assign(clobbered.begin(), clobbered.end());
    if (emit_promotions) {
      std::vector<StreamedPull> pulls;
      std::vector<flyx_res_piece*> pull_ptrs;
      auto collect_pull = [&](int step, flyx_res_piece& fp) {
        if (fp.bytes == 0 || fp.arena_offset == FLYX_RES_NO_ARENA_OFFSET) return;
        pulls.push_back({fp.object, step, fp.arena_offset, fp.offset, fp.bytes, false});
        pull_ptrs.push_back(&fp);
      };
      for (flyx_res_piece& fp : out.pull_before_first) collect_pull(0, fp);
      for (size_t si = 0; si < out.steps.size(); ++si) {
        const flyx_res_step& st = out.steps[si];
        for (uint32_t k = 0; k < st.pull_count; ++k) collect_pull(int(si), out.pieces[st.pull_offset + k]);
      }
      compute_in_place_promotions(*decode_layout, writes, pulls);
      for (size_t i = 0; i < pulls.size(); ++i) {
        if (pulls[i].promote_in_place) pull_ptrs[i]->flags |= FLYX_RES_PIECE_PROMOTE;
      }
    }
  }

  out.rebind_pointers();
  return out;
}

bool held_by_session(interfaces::ObjectKind kind, interfaces::OwnerKind owner) {
  using interfaces::ObjectKind;
  using interfaces::OwnerKind;
  return (kind == ObjectKind::kv_exact || kind == ObjectKind::recurrent_state) && owner != OwnerKind::visit &&
         owner != OwnerKind::drafter;
}

bool always_resident(interfaces::ObjectKind kind, interfaces::OwnerKind owner) {
  return kind == interfaces::ObjectKind::kv_exact && owner == interfaces::OwnerKind::drafter;
}

bool lives_in_decode_seq_allocation(interfaces::ObjectKind kind, interfaces::OwnerKind owner) {
  using interfaces::ObjectKind;
  return kind == ObjectKind::row_result || kind == ObjectKind::feature_tap || held_by_session(kind, owner);
}

}  // namespace flyx::plan
