// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/plan/resource_walk.h"

#include <algorithm>
#include <span>
#include <utility>

#include "core/plan/manifest_objects.h"
#include "core/plan/piece_runs.h"
#include "core/plan/stage_ring.h"
#include "core/plan/stream_arena.h"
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
  if (options.held_granule_bytes == 0) return "the pool's granule must be positive";
  return index.error();
}

// Places every object's pieces on the steps, then measures what the steps hold: on the host (HostCopies), in the
// arena (measure_stream_arena) and in the pool.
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
    if (lends_pooled_) return invalid("a decode plan lends an object of the pool, which its graphs read in place");

    r_.stage_ring_floor_bytes = options_.stage_ring_floor_bytes;
    r_.stage_ring_bytes = kept_stage_ring_bytes(
        compute_stage_ring_bytes(m_, r_, plan_.pull_ahead, largest_staged_), options_.stage_ring_floor_bytes);
    host_.measure(r_);
    sum_steps();
    if (!size_arena()) return invalid("the walk's streamed pieces do not pair into a transient arena");
    r_.held_peak_bytes = pool_bytes();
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
    const ResourceObject& o = m_.objects[size_t(p.object)];
    lends_pooled_ |= options_.decode && kind_in_mask(o.kind, options_.stream_arena_kind_mask) &&
                     !lives_in_decode_seq_allocation(o.kind, o.owner.kind);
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
      w.workspace_bytes = m_.steps[s].workspace_bytes;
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

  // Sizes the one arena that holds what the steps use in passing: one, so that steps whose streamed peak and workspace
  // peak differ do not take the sum of the two.
  bool size_arena() {
    StreamArenaOptions arena_options;
    arena_options.object_kind_mask = options_.stream_arena_kind_mask;
    arena_options.decode = options_.decode;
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

  // What the pool holds from the first step to the last: the arena with the resident weights packed beside it, and the
  // other residents at their own addresses, a sparse one's touched granules.
  uint64_t pool_bytes() const {
    const uint64_t granule = options_.held_granule_bytes;
    uint64_t weights = 0, granules = 0;
    for (const ResourceObject& o : m_.objects) {
      if (plan_.keep[size_t(o.id)] != Keep::resident || o.bytes == 0 || held_by_session(o.kind, o.owner.kind) ||
          !kind_in_mask(o.kind, options_.stream_arena_kind_mask) ||
          (options_.decode && lives_in_decode_seq_allocation(o.kind, o.owner.kind))) {
        continue;
      }
      if (is_weight_object_kind(o.kind)) {
        weights = align_pool_slot(weights) + o.bytes;
      } else {
        granules += ceil_granules(index_.committed_bytes(size_t(o.id), granule), granule);
      }
    }
    return (granules + ceil_granules(r_.stream_arena_bytes + weights, granule)) * granule;
  }

  const WalkIndex& index_;
  const ResourceManifest& m_;
  const WalkPlan& plan_;
  const WalkOptions& options_;
  WalkResult r_;
  HostCopies host_;
  Held lent_{Keep::lent, false, {}}, streamed_{Keep::streamed, false, {}}, prefetched_{Keep::streamed, true, {}};
  uint64_t largest_staged_ = 0;
  bool lends_pooled_ = false;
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

bool always_resident(interfaces::ObjectKind kind, interfaces::OwnerKind owner) {
  return kind == interfaces::ObjectKind::kv_exact && owner == interfaces::OwnerKind::drafter;
}

}  // namespace flyx::plan
