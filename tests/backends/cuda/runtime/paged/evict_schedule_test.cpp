// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// A pass's evictions (backends/cuda/runtime/paged/evict_schedule.h): Decision 3's tier route, segments of at least
// 64 MiB fenced at their earliest write, the translate-time fence check (early writes, unwaited preloads and host
// reads), segments in flight across passes, and the 4 x 16 MiB pageable staging ring (chunking, wraparound, in-order
// events, abort and drain), and a phase switch's in-place swap lanes (transfer_schedule.h's CopyLaneHazards: cross-lane
// waits, deferred host work, every completion order of a sole-copy swap with a shared pinned span).  No GPU.
#include "backends/cuda/runtime/paged/evict_schedule.h"
#include "backends/cuda/runtime/paged/transfer_schedule.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <set>
#include <string>
#include <vector>

#include "tests/common/check.h"

using flyx::test::check;
namespace paged = flyx::cuda::paged;
using paged::D2hJobState;
using paged::D2hRingChunk;
using paged::D2hSlotState;
using paged::EvictAccess;
using paged::EvictAccessKind;
using paged::EvictClobber;
using paged::EvictFenceError;
using paged::EvictSegment;
using paged::EvictTier;
using paged::ArenaAccess;
using paged::CopyLane;
using paged::LaneTicket;

namespace {

constexpr size_t MiB = size_t(1) << 20;

EvictClobber evict(int id, size_t offset_mib, size_t mib, int step, EvictTier tier = EvictTier::pinned) {
  return EvictClobber{id, offset_mib * MiB, mib * MiB, step, true, tier};
}

bool has(const std::vector<paged::EvictFenceViolation>& v, EvictFenceError e, size_t access) {
  for (const auto& x : v) {
    if (x.error == e && x.access_index == access) return true;
  }
  return false;
}

void test_assign_tiers() {
  std::vector<EvictClobber> c = {evict(1, 0, 40, 3), evict(2, 40, 30, 1), evict(3, 70, 20, 2), evict(4, 90, 8, 5)};
  c.push_back(EvictClobber{5, 100 * MiB, 4 * MiB, 0, false, EvictTier::pageable});
  const size_t used = paged::assign_evict_tiers(&c, 64 * MiB);
  // Earliest first: 2 (30, step 1) pinned, 3 (20, step 2) pinned, 1 (40, step 3) does not fit, 4 (8) fits.
  check(c[1].dst_tier == EvictTier::pinned && c[2].dst_tier == EvictTier::pinned, "the earliest writes go pinned");
  check(c[0].dst_tier == EvictTier::pageable, "an eviction past the pinned room goes pageable");
  check(c[3].dst_tier == EvictTier::pinned, "a later smaller one still fits the room");
  check(used == 58 * MiB, "the pinned bytes given out");
  check(c[4].dst_tier == EvictTier::pageable, "a clobber that is not an eviction is left alone");
  check(paged::assign_evict_tiers(&c, 0) == 0 && c[1].dst_tier == EvictTier::pageable, "no pinned room: all pageable");
}

void test_segments() {
  // Pinned evictions of 16 MiB each, steps out of order, plus a non-eviction and a pageable one.
  std::vector<EvictClobber> c = {
      evict(1, 0, 16, 4),   evict(2, 16, 16, 2),  evict(3, 32, 16, 2), evict(4, 48, 16, 7),
      evict(5, 64, 16, 1),  evict(6, 80, 16, 9),  evict(7, 96, 16, 9), evict(8, 112, 16, 3),
      evict(9, 128, 16, 12), evict(10, 400, 32, 5, EvictTier::pageable),
  };
  c.push_back(EvictClobber{11, 200 * MiB, 64 * MiB, 0, false, EvictTier::pinned});
  const auto segs = paged::build_evict_segments(c);
  // Pinned order by (step, offset): 5(1) 2(2) 3(2) 8(3) | 1(4) 4(7) 6(9) 7(9) | 9(12) -> joins the second.
  check(segs.size() == 3, "two pinned segments and one pageable");
  size_t pinned = 0;
  std::set<int> ids;
  for (const EvictSegment& s : segs) {
    for (const auto& it : s.items) ids.insert(it.object_id);
    if (s.dst_tier == EvictTier::pinned) {
      ++pinned;
      check(s.bytes >= paged::kEvictMinSegmentBytes, "a pinned segment holds at least 64 MiB");
    }
    int min_step = 1 << 30;
    for (const auto& it : s.items) {
      min_step = std::min(min_step, it.first_write_step);
      check(it.dst_tier == s.dst_tier, "a segment's items share its tier");
    }
    check(s.fence_step == min_step, "a segment's fence is its earliest first write");
  }
  check(pinned == 2, "two pinned segments");
  check(ids.count(11) == 0 && ids.size() == 10, "every eviction once, the non-eviction left out");
  check(segs[0].fence_step == 1 && segs[0].items.size() == 4 && segs[0].dst_tier == EvictTier::pinned,
        "the first segment: steps 1-3, fenced at 1");
  check(segs[0].runs.size() == 3 && segs[0].runs[0].lo == 16 * MiB && segs[0].runs[0].hi == 48 * MiB &&
            segs[0].runs[1].lo == 64 * MiB && segs[0].runs[2].lo == 112 * MiB,
        "its runs merge adjacent items and keep the gaps (other segments' bytes)");
  check(segs[0].lo == 16 * MiB && segs[0].hi == 128 * MiB, "its bounds");
  check(segs[1].fence_step == 4 && segs[1].items.size() == 5, "the second: steps 4-12, the remainder joined it");
  check(segs[2].dst_tier == EvictTier::pageable && segs[2].fence_step == 5 && segs[2].bytes == 32 * MiB,
        "a tier below 64 MiB in all is one segment");
  // Ordered by fence step.
  for (size_t i = 1; i < segs.size(); ++i) check(segs[i - 1].fence_step <= segs[i].fence_step, "ordered by fence");
  check(paged::validate_evict_fences(segs, {}).empty(), "built segments are well-formed");

  // A smaller minimum makes more segments; each fence never later than its items' writes.
  paged::EvictGroupingParams small;
  small.min_segment_bytes = 16 * MiB;
  const auto fine = paged::build_evict_segments(c, small);
  check(fine.size() == 10, "a 16 MiB minimum: one segment per item");
  check(paged::build_evict_segments({}, {}).empty(), "no clobbers, no segments");
}

void test_index_queries() {
  // A long run that starts first and reaches past later short ones (max_hi lookback).
  std::vector<EvictClobber> c = {evict(1, 0, 100, 0), evict(2, 200, 4, 1), evict(3, 300, 4, 2)};
  paged::EvictGroupingParams p;
  p.min_segment_bytes = 1;
  const auto segs = paged::build_evict_segments(c, p);
  const paged::EvictFenceIndex index(segs);
  check(index.overlapping(50 * MiB, 51 * MiB) == std::vector<size_t>{0}, "inside the long run");
  check(index.overlapping(100 * MiB, 200 * MiB).empty(), "the gap between runs");
  check(index.overlapping(99 * MiB, 201 * MiB) == std::vector<size_t>({0, 1}), "a range meeting two runs");
  check(index.overlapping(0, 1000 * MiB).size() == 3, "a range over all");
  check(index.overlapping(5 * MiB, 5 * MiB).empty(), "an empty range meets nothing");
  check(index.segment_of(3) == size_t(2) && !index.segment_of(9).has_value(), "segment by object");
}

void test_validator() {
  std::vector<EvictClobber> c = {evict(1, 0, 32, 3), evict(2, 32, 32, 5), evict(3, 128, 64, 6, EvictTier::pageable)};
  const auto segs = paged::build_evict_segments(c);  // pinned [0,64) fence 3; pageable [128,192) fence 6
  check(segs.size() == 2 && segs[0].fence_step == 3 && segs[1].fence_step == 6, "two segments");
  std::vector<EvictAccess> a;
  a.push_back({EvictAccessKind::step_write, 3, 0, 1 * MiB, 1, {}});           // 0: at the fence: fine
  a.push_back({EvictAccessKind::step_write, 2, 40 * MiB, 41 * MiB, 2, {}});   // 1: before the fence: violation
  a.push_back({EvictAccessKind::step_write, 2, 64 * MiB, 128 * MiB, 9, {}});  // 2: the gap: fine
  a.push_back({EvictAccessKind::step_write, 1, 10 * MiB, 11 * MiB, 9, {0}});  // 3: early, waits explicitly: fine
  a.push_back({EvictAccessKind::preload_write, 9, 150 * MiB, 151 * MiB, 3, {}});  // 4: preload unwaited
  a.push_back({EvictAccessKind::preload_write, 9, 150 * MiB, 151 * MiB, 3, {1}});  // 5: preload waited: fine
  a.push_back({EvictAccessKind::host_read, 0, 0, 0, 2, {}});   // 6: host read of an evicted object, unwaited
  a.push_back({EvictAccessKind::host_read, 0, 0, 0, 2, {0}});  // 7: waited: fine
  a.push_back({EvictAccessKind::host_read, 0, 0, 0, 42, {}});  // 8: not evicted: fine
  a.push_back({EvictAccessKind::step_write, 5, 60 * MiB, 130 * MiB, 9, {}});  // 9: meets both; early for the second
  a.push_back({EvictAccessKind::host_read, 0, 0, 0, 3, {0}});  // 10: waits on the wrong segment
  const auto v = paged::validate_evict_fences(segs, a);
  check(has(v, EvictFenceError::write_before_fence, 1), "a write before its segment's fence is caught");
  check(has(v, EvictFenceError::preload_not_waited, 4), "a preload that does not wait is caught");
  check(has(v, EvictFenceError::host_read_not_waited, 6), "an unwaited host read of an evicted object is caught");
  check(has(v, EvictFenceError::write_before_fence, 9), "a write spanning two segments, early for one, is caught");
  check(has(v, EvictFenceError::host_read_not_waited, 10), "waiting on the wrong segment is caught");
  size_t from9 = 0;
  for (const auto& x : v) from9 += x.access_index == 9 ? 1 : 0;
  check(from9 == 1, "only the segment it is early for");
  check(v.size() == 5, "nothing else flagged");

  // A malformed segment, and two segments evicting the same bytes.
  auto bad = segs;
  bad[0].fence_step = 4;  // item 1's first write is step 3
  bad.push_back(bad[1]);
  const auto vb = paged::validate_evict_fences(bad, {});
  bool before = false;
  bool overlap = false;
  for (const auto& x : vb) {
    before = before || x.error == EvictFenceError::item_before_fence;
    overlap = overlap || x.error == EvictFenceError::segments_overlap;
  }
  check(before, "an item written before its segment's fence is caught");
  check(overlap, "two segments evicting the same bytes are caught");
}

void test_tracker_multi_pass() {
  paged::EvictFenceTracker t;
  const auto pass1 = paged::build_evict_segments({evict(1, 0, 64, 2), evict(2, 64, 64, 4)});
  const uint64_t e1 = t.arm(pass1);
  check(t.pending_count() == 2 && t.armed_passes() == 1, "pass 1 armed");
  // Pass 2 evicts object 1 again (reloaded in between) from other slot bytes, and object 3.
  const auto pass2 = paged::build_evict_segments({evict(1, 256, 64, 1), evict(3, 0, 64, 3)});
  const uint64_t e2 = t.arm(pass2);
  check(e2 == e1 + 1 && t.pending_count() == 4 && t.armed_passes() == 2, "pass 2 re-arms beside pass 1");
  auto p1 = t.pending_for_object(1);
  check(p1.size() == 2 && p1[0].epoch == e1 && p1[1].epoch == e2, "object 1 waits on both passes' segments");
  check(t.pending_overlapping(10 * MiB, 11 * MiB).size() == 2, "bytes [0,64) pending in both passes");
  check(!t.complete({e2, 7}), "an unknown segment index is refused");
  check(!t.complete({99, 0}), "an unknown pass is refused");
  check(t.complete({e1, 0}), "pass 1's first segment completes");
  check(!t.complete({e1, 0}), "a completion seen twice is refused");
  p1 = t.pending_for_object(1);
  check(p1.size() == 1 && p1[0].epoch == e2, "only pass 2's segment holds object 1 now");
  check(t.complete({e1, 1}) && t.armed_passes() == 1, "pass 1 done: dropped");
  check(!t.complete({e1, 1}), "a stale completion of a retired pass is refused");
  check(t.pending_overlapping(10 * MiB, 11 * MiB).size() == 1, "only pass 2 still reads [0,64)");
  check(t.complete({e2, 0}) && t.complete({e2, 1}) && t.pending_count() == 0 && t.armed_passes() == 0,
        "pass 2 done: nothing pending");
  check(t.arm({}) == e2 + 1 && t.armed_passes() == 0, "a pass with no evictions arms nothing");
  check(t.pending_for_object(1).empty(), "no pending host reads");
}

void test_ring_chunking_and_wraparound() {
  paged::PageableD2hRingState ring;  // 4 x 16 MiB
  check(ring.slot_count() == 4 && ring.slot_bytes() == 16 * MiB, "Decision 3's default ring");
  const uint64_t a = ring.enqueue(40 * MiB, 101);  // 16 + 16 + 8
  const uint64_t b = ring.enqueue(50 * MiB, 102);  // 16 + 16 + 16 + 2
  const uint64_t z = ring.enqueue(0, 103);
  check(ring.job_state(z) == D2hJobState::done, "an empty job is done at once");
  std::vector<D2hRingChunk> issued;
  while (auto ch = ring.issue_next()) issued.push_back(*ch);
  check(issued.size() == 4, "four chunks fill the four slots");
  check(issued[0].job == a && issued[0].bytes == 16 * MiB && issued[2].job == a && issued[2].bytes == 8 * MiB &&
            issued[2].job_offset == 32 * MiB,
        "the 40 MiB job in 16+16+8");
  check(issued[3].job == b && issued[3].job_offset == 0 && issued[3].tag == 102, "the next job starts in slot 3");
  for (size_t i = 0; i < 4; ++i) check(issued[i].slot == i, "slots in ring order");
  check(ring.slot_offset(3) == 48 * MiB, "slot offsets");
  check(!ring.issue_next() && ring.can_progress(), "the ring is full but can progress");

  // Events complete in issue order: slot 1's done but slot 0's not -> nothing moves.
  std::set<uint64_t> done_seq = {issued[1].seq};
  auto event_done = [&](const D2hRingChunk& c) { return done_seq.count(c.seq) > 0; };
  check(ring.poll_d2h(event_done) == 0, "an event after a pending one waits (one copy stream)");
  done_seq.insert(issued[0].seq);
  check(ring.poll_d2h(event_done) == 2 && ring.cpu_pending_slots() == 2, "both move once the first is done");
  check(!ring.issue_next(), "slot 0 is still waiting for its CPU copy");
  auto cpu = ring.next_cpu_copy();
  check(cpu && cpu->slot == 0 && !cpu->aborted, "the oldest CPU copy first");
  check(ring.finish_cpu_copy(0) && !ring.finish_cpu_copy(0), "a slot's CPU copy finishes once");
  auto next = ring.issue_next();
  check(next && next->slot == 0 && next->job == b && next->job_offset == 16 * MiB, "wraparound into slot 0");
  check(!ring.issue_next(), "slot 1 still pending: the ring waits in order");
  check(ring.check_invariants(), "invariants mid-flight");

  // Drive everything to the end.
  std::vector<uint64_t> completed;
  std::vector<size_t> slot_order;
  for (int guard = 0; guard < 1000 && !ring.drained(); ++guard) {
    while (auto ch = ring.issue_next()) slot_order.push_back(ch->slot);
    ring.poll_d2h([](const D2hRingChunk&) { return true; });
    while (auto c = ring.next_cpu_copy()) ring.finish_cpu_copy(c->slot);
    for (uint64_t j : ring.take_completed_jobs()) completed.push_back(j);
    check(ring.check_invariants(), "invariants while draining");
  }
  check(ring.drained() && !ring.can_progress(), "the ring drains");
  check(slot_order == std::vector<size_t>({1, 2}), "the remaining chunks wrap through slots 1, 2");
  check(ring.job_state(a) == D2hJobState::done && ring.job_state(b) == D2hJobState::done, "both jobs done");
  check(completed.size() == 3 && completed[0] == z && completed[1] == a && completed[2] == b,
        "jobs complete in order");
  ring.forget_settled();
  check(ring.job_state(a) == D2hJobState::unknown, "settled jobs forgotten");
}

void test_ring_abort() {
  paged::PageableD2hRingState ring;
  const uint64_t a = ring.enqueue(64 * MiB);  // 4 chunks
  const uint64_t b = ring.enqueue(64 * MiB);  // 4 chunks
  std::vector<D2hRingChunk> issued;
  while (auto ch = ring.issue_next()) issued.push_back(*ch);
  check(issued.size() == 4 && issued.back().job == a, "job a fills the ring");
  std::set<uint64_t> done_seq = {issued[0].seq, issued[1].seq};
  auto event_done = [&](const D2hRingChunk& c) { return done_seq.count(c.seq) > 0; };
  ring.poll_d2h(event_done);  // slots 0, 1 -> cpu pending; 2, 3 still in flight
  check(ring.abort_job(a) && !ring.abort_job(a), "abort a once");
  check(ring.job_state(a) == D2hJobState::aborted && ring.job_slots_held(a) == 4, "aborted, its slots still held");
  check(ring.job_state(b) == D2hJobState::queued, "job b untouched");
  auto cpu = ring.next_cpu_copy();
  check(cpu && cpu->aborted, "a pending CPU copy of an aborted job is flagged");
  check(ring.finish_cpu_copy(cpu->slot), "finishing (skipping) it frees the slot");
  done_seq.insert(issued[2].seq);
  done_seq.insert(issued[3].seq);
  check(ring.poll_d2h(event_done) == 2 && ring.cpu_pending_slots() == 1, "in-flight aborted chunks free at once");
  check(ring.slot_state(2) == D2hSlotState::free && ring.slot_state(3) == D2hSlotState::free, "slots 2, 3 free");
  ring.finish_cpu_copy(ring.next_cpu_copy()->slot);
  check(ring.job_slots_held(a) == 0, "the aborted job holds no slot");
  // Job b runs to completion in the freed ring.
  for (int guard = 0; guard < 100 && !ring.drained(); ++guard) {
    while (ring.issue_next()) {
    }
    ring.poll_d2h([](const D2hRingChunk&) { return true; });
    while (auto c = ring.next_cpu_copy()) ring.finish_cpu_copy(c->slot);
  }
  check(ring.drained() && ring.job_state(b) == D2hJobState::done, "b completes after a's abort");
  auto completed = ring.take_completed_jobs();
  check(completed.size() == 1 && completed[0] == b, "only b is reported complete");

  // abort_all with work queued, in flight and CPU-pending: no deadlock, drains, nothing completes.
  const uint64_t c = ring.enqueue(100 * MiB);
  const uint64_t d = ring.enqueue(5 * MiB);
  while (ring.issue_next()) {
  }
  ring.poll_d2h([](const D2hRingChunk& ch) { return ch.slot < 2; });  // slots 0, 1 copied; 2, 3 in flight
  check(ring.abort_all() == 2 && ring.queued_jobs() == 0, "abort_all aborts both open jobs");
  check(!ring.issue_next(), "nothing more is issued after abort_all");
  int steps = 0;
  while (!ring.drained() && steps++ < 100) {
    check(ring.can_progress(), "an undrained ring can always progress");
    ring.poll_d2h([](const D2hRingChunk&) { return true; });
    if (auto cc = ring.next_cpu_copy()) {
      check(cc->aborted, "every pending copy is flagged aborted");
      ring.finish_cpu_copy(cc->slot);
    }
    check(ring.check_invariants(), "invariants while aborting");
  }
  check(ring.drained(), "the aborted ring drains");
  check(ring.job_state(c) == D2hJobState::aborted && ring.job_state(d) == D2hJobState::aborted, "both aborted");
  check(ring.take_completed_jobs().empty(), "no aborted job reports complete");
  // The ring is reusable after the drain.
  const uint64_t e = ring.enqueue(1 * MiB);
  auto ch = ring.issue_next();
  check(ch && ch->job == e && ch->bytes == 1 * MiB, "a new job after the drain");
}

// Seeded random driving of a small ring (3 x 1 MiB) with random event timing, CPU copy order and aborts.
void test_ring_random() {
  paged::PageableD2hRingParams p;
  p.slot_count = 3;
  p.slot_bytes = 1 * MiB;
  paged::PageableD2hRingState ring(p);
  uint64_t x = 0x243f6a8885a308d3ull;
  auto rnd = [&]() {
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    return x;
  };
  std::vector<uint64_t> jobs;
  bool ok = true;
  for (int i = 0; i < 3000; ++i) {
    switch (rnd() % 6) {
      case 0:
        jobs.push_back(ring.enqueue(size_t(rnd() % (5 * MiB))));
        break;
      case 1:
        ring.issue_next();
        break;
      case 2:
        ring.poll_d2h([&](const D2hRingChunk&) { return rnd() % 3 != 0; });
        break;
      case 3: {
        // Any pending slot, not only the oldest (CPU copies on several threads).
        std::vector<size_t> pend;
        for (size_t s = 0; s < ring.slot_count(); ++s) {
          if (ring.slot_state(s) == D2hSlotState::cpu_copy_pending) pend.push_back(s);
        }
        if (!pend.empty()) ok = ok && ring.finish_cpu_copy(pend[rnd() % pend.size()]);
        break;
      }
      case 4:
        if (!jobs.empty() && rnd() % 4 == 0) ring.abort_job(jobs[rnd() % jobs.size()]);
        break;
      default:
        ring.take_completed_jobs();
        break;
    }
    ok = ok && ring.check_invariants() && (ring.drained() || ring.can_progress());
  }
  int guard = 0;
  while (!ring.drained() && guard++ < 100000) {
    ok = ok && ring.can_progress();
    ring.issue_next();
    ring.poll_d2h([](const D2hRingChunk&) { return true; });
    if (auto c = ring.next_cpu_copy()) ring.finish_cpu_copy(c->slot);
  }
  check(ok, "random driving keeps the invariants and never stalls");
  check(ring.drained(), "and drains");
  for (uint64_t j : jobs) {
    const auto s = ring.job_state(j);
    ok = ok && (s == D2hJobState::done || s == D2hJobState::aborted);
  }
  check(ok, "every job ends done or aborted");
}


// ---- In-place swap lanes (CopyLaneHazards) ----

using Lanes = paged::CopyLaneHazards<std::string>;

void test_lane_waits() {
  Lanes h;
  // d2h batch 1 reads [0, 16) (an eviction source); h2d batch 1 writes [16, 32) (an unrelated promotion).
  check(h.require(CopyLane::d2h, {{0, 16 * MiB, false}}) == 0, "nothing pending: no wait");
  const LaneTicket d1 = h.close(CopyLane::d2h, {{0, 16 * MiB, false}});
  check(h.require(CopyLane::h2d, {{16 * MiB, 16 * MiB, true}}) == 0, "a write beside a pending read does not wait");
  const LaneTicket h1 = h.close(CopyLane::h2d, {{16 * MiB, 16 * MiB, true}});
  check(d1.seq == 1 && h1.seq == 1 && d1.epoch == h1.epoch, "per-lane sequence numbers from 1");
  // A write into the eviction's source waits for it (write after read); a read of it does not (read after read).
  check(h.require(CopyLane::h2d, {{0, MiB, false}}) == 0, "a read beside a pending read does not wait");
  check(h.require(CopyLane::h2d, {{8 * MiB, 16 * MiB, true}}) == 1, "a write over a pending D2H source waits for it");
  check(h.require(CopyLane::h2d, {{4 * MiB, MiB, true}}) == 0, "the lane already waits for it: no second wait");
  (void)h.close(CopyLane::h2d, {{8 * MiB, 16 * MiB, true}});
  // Read after write across lanes: a D2H reading bytes an h2d batch wrote waits for that batch, the latest one.
  check(h.require(CopyLane::d2h, {{20 * MiB, MiB, false}}) == 2, "a read of pending h2d writes waits for the latest");
  (void)h.close(CopyLane::d2h, {{20 * MiB, MiB, false}});
  check(h.require(CopyLane::d2h, {{17 * MiB, MiB, false}}) == 0, "the d2h lane already waits past batch 1");
  // Once a batch completed, conflicts with it cost no wait.
  (void)h.complete(h.ticket(CopyLane::d2h, 2));
  check(h.require(CopyLane::h2d, {{0, 32 * MiB, true}}) == 0, "a completed batch costs no wait");
  check(h.require(CopyLane::h2d, {{0, 0, true}}) == 0, "an empty access waits for nothing");
  // Write after write across lanes.
  Lanes w;
  (void)w.close(CopyLane::h2d, {{0, MiB, true}});
  check(w.require(CopyLane::d2h, {{0, MiB, true}}) == 1, "a write after a pending write waits for it");
}

void test_lane_deferred_work() {
  Lanes h;
  const LaneTicket h1 = h.close(CopyLane::h2d, {{0, MiB, true}});
  check(h.defer(h1, "release P0"), "work deferred to a pending batch");
  const LaneTicket d1 = h.close(CopyLane::d2h, {{MiB, MiB, false}});
  check(h.defer(d1, "publish W99"), "and to the other lane's");
  const LaneTicket h2 = h.close(CopyLane::h2d, {{2 * MiB, MiB, true}});
  check(h.defer(h2, "release P1"), "a later batch's work");
  check(h.deferred_through(CopyLane::h2d, 1) == 1 && h.deferred_through(CopyLane::h2d, 0) == 0,
        "the latest batch with work at or before a mark: earlier waves only");
  // Completion of one lane releases nothing of the other.
  auto due = h.complete(d1);
  check(due == std::vector<std::string>{"publish W99"}, "a D2H completion publishes its eviction only");
  // Out of order across lanes, in order within one: completing h2d batch 2 covers batch 1.
  due = h.complete(h2);
  check((due == std::vector<std::string>{"release P0", "release P1"}), "a lane's completion covers its earlier batches");
  check(h.complete(h1).empty(), "an already covered ticket retires nothing");
  check(!h.defer(h1, "late"), "work cannot be deferred to a completed batch");
  check(!h.defer(h.ticket(CopyLane::h2d, 9), "future"), "nor to a batch not issued");
  check(h.deferred_count() == 0, "nothing left");
}

void test_lane_epochs_and_rollback() {
  Lanes h;
  const LaneTicket h1 = h.close(CopyLane::h2d, {{0, MiB, true}});
  (void)h.defer(h1, "release P0");
  const LaneTicket d1 = h.close(CopyLane::d2h, {{0, MiB, false}});
  (void)h.defer(d1, "publish W99");
  // A failure: neither batch is known complete.  The caller gets the work back to decide on (keep the pinned
  // source, publish nothing unverified); none of it is due.
  const auto undone = h.reset();
  check(undone.size() == 2 && undone[0].second == "release P0" && undone[1].second == "publish W99",
        "reset hands back the pending work, h2d first");
  check(h.epoch() == h1.epoch + 1 && h.deferred_count() == 0 && h.issued(CopyLane::h2d) == 0, "a new epoch, empty");
  // The new epoch reuses sequence number 1; the old event's completion must not retire it.
  const LaneTicket n1 = h.close(CopyLane::h2d, {{0, MiB, true}});
  (void)h.defer(n1, "release Q");
  check(n1.seq == h1.seq, "the new batch has the stale ticket's number");
  check(h.complete(h1).empty() && h.completed(CopyLane::h2d) == 0, "a stale completion retires nothing");
  check(!h.defer(h1, "stale"), "nor accepts work");
  check(h.require(CopyLane::d2h, {{0, MiB, false}}) == 1, "the old D2H source's conflict is forgotten, the new kept");
  check(h.complete(n1) == std::vector<std::string>{"release Q"}, "the new batch completes normally");
}

// Every completion order of copies on the two FIFO lanes, with the waits the tracker asked for, checking each read
// against the value its program order expects.  `deps[i]`: ops op i waits for (cross-lane waits, CPU waits).
struct SimOp {
  CopyLane lane;
  std::map<std::string, int> reads;   // location -> expected value
  std::map<std::string, int> writes;  // location -> value written
  std::vector<size_t> deps;
};

// The number of valid orders, or -1 when some order reads a wrong value.
long count_orders(const std::vector<SimOp>& ops, std::map<std::string, int> mem, std::vector<bool> done = {}) {
  if (done.empty()) done.assign(ops.size(), false);
  bool all = true;
  long count = 0;
  for (size_t i = 0; i < ops.size(); ++i) {
    if (done[i]) continue;
    all = false;
    bool ready = true;
    for (size_t j = 0; j < i; ++j) {
      if (!done[j] && ops[j].lane == ops[i].lane) ready = false;  // FIFO within a lane
    }
    for (size_t d : ops[i].deps) ready = ready && done[d];
    if (!ready) continue;
    for (const auto& [loc, v] : ops[i].reads) {
      if (mem[loc] != v) return -1;
    }
    auto next = mem;
    for (const auto& [loc, v] : ops[i].writes) next[loc] = v;
    auto d = done;
    d[i] = true;
    const long sub = count_orders(ops, next, d);
    if (sub < 0) return -1;
    count += sub;
  }
  return all ? 1 : count;
}

// The sole-copy swap, issued as PhaseSwitch issues its waves.  Arena slot A [0, 16) holds W99's only copy, B and C
// other slots; pinned span P0 holds W0 (bound for A), PX holds X (bound for B).
//   wave 1: evict W99: A -> S                                    d2h 1
//   wave 2: promote X: PX -> B (frees PX after)                   h2d 1
//           evict W5: C -> a fresh span                           d2h 2
//   wave 3: promote W0: P0 -> A (the first layer's weights)       h2d 2
//           evict W7: E -> a span; the CPU first waits for the earlier waves' promotions (deferred_through), so PX
//           is free again and this eviction reuses it              d2h 3
struct SwapCase {
  std::vector<SimOp> ops;  // 0 D1, 1 H1, 2 D2, 3 H2, 4 D3
  int device_wait[5] = {};
  int cpu_wait[5] = {};
  bool px_reused = false;
};

SwapCase build_swap() {
  constexpr size_t A = 0, B = 16 * MiB, C = 32 * MiB, E = 48 * MiB, slot = 16 * MiB;
  Lanes h;
  SwapCase sc;
  std::set<std::string> free_spans;
  auto evict = [&](size_t op, size_t lo, const std::string& published, int h2d_before_wave) {
    sc.cpu_wait[op] = h.deferred_through(CopyLane::h2d, h2d_before_wave);
    for (const std::string& span : h.complete(h.ticket(CopyLane::h2d, sc.cpu_wait[op]))) free_spans.insert(span);
    sc.device_wait[op] = h.require(CopyLane::d2h, {{lo, slot, false}});
    (void)h.defer(h.close(CopyLane::d2h, {{lo, slot, false}}), published);
  };
  auto promote = [&](size_t op, size_t lo, const std::string& source) {
    sc.device_wait[op] = h.require(CopyLane::h2d, {{lo, slot, true}});
    (void)h.defer(h.close(CopyLane::h2d, {{lo, slot, true}}), source);
  };
  int before = h.issued(CopyLane::h2d);
  evict(0, A, "W99 valid", before);
  before = h.issued(CopyLane::h2d);
  promote(1, B, "PX");
  evict(2, C, "W5 valid", before);
  before = h.issued(CopyLane::h2d);
  promote(3, A, "P0");
  const bool px_free_before = free_spans.count("PX") == 1;
  evict(4, E, "W7 valid", before);
  sc.px_reused = !px_free_before && free_spans.count("PX") == 1 && free_spans.count("P0") == 0;
  const std::string d3_dst = sc.px_reused ? "PX" : "fresh3";

  sc.ops = {
      {CopyLane::d2h, {{"A", 99}}, {{"S", 99}}, {}},
      {CopyLane::h2d, {{"PX", 'X'}}, {{"B", 'X'}}, {}},
      {CopyLane::d2h, {{"C", 5}}, {{"fresh2", 5}}, {}},
      {CopyLane::h2d, {{"P0", 0}}, {{"A", 0}}, {}},
      {CopyLane::d2h, {{"E", 7}}, {{d3_dst, 7}}, {}},
  };
  // A device wait names the other lane's batch; a CPU wait an h2d batch (the batch numbers of these ops).
  const size_t d2h_op[] = {0, 0, 2, 4}, h2d_op[] = {0, 1, 3};
  for (size_t op = 0; op < 5; ++op) {
    if (sc.device_wait[op]) {
      sc.ops[op].deps.push_back(sc.ops[op].lane == CopyLane::h2d ? d2h_op[sc.device_wait[op]]
                                                                 : h2d_op[sc.device_wait[op]]);
    }
    if (sc.cpu_wait[op]) sc.ops[op].deps.push_back(h2d_op[sc.cpu_wait[op]]);
  }
  return sc;
}

const std::map<std::string, int> kSwapStart = {{"A", 99}, {"B", -1}, {"C", 5}, {"E", 7}, {"P0", 0}, {"PX", 'X'}};

void test_swap_orders() {
  const SwapCase sc = build_swap();
  check(sc.device_wait[1] == 0, "a promotion into a free slot starts at once");
  check(sc.device_wait[3] == 1, "W0 into A waits for W99's D2H out of A");
  check(sc.device_wait[2] == 0 && sc.device_wait[4] == 0, "evictions wait for no promotion on the device");
  check(sc.cpu_wait[0] == 0 && sc.cpu_wait[2] == 0, "no CPU wait before evictions with no earlier promotion");
  check(sc.cpu_wait[4] == 1, "wave 3's evictions wait for wave 2's promotion only, not wave 3's own");
  check(sc.px_reused, "the shared pinned span is handed out again only after its H2D completed");
  const long orders = count_orders(sc.ops, kSwapStart);
  check(orders > 0, "every completion order reads the right bytes (W99 leaves A before W0 lands, X read before PX reused)");
  // Draining both streams after each wave leaves 1 x 2 x 2 orders: D1 | {H1, D2} | {H2, D3}.
  check(orders > 4, "more completion orders than draining each wave allows");
  auto with_edge = [&](size_t before, size_t after) {
    std::vector<SimOp> probe = sc.ops;
    probe[after].deps.push_back(before);
    return count_orders(probe, kSwapStart) > 0;
  };
  check(with_edge(1, 0), "wave 2's promotion may finish while wave 1's eviction still runs");
  check(with_edge(3, 2) && with_edge(3, 4), "W0's H2D (the first layer) waits for no later eviction");
  check(with_edge(4, 3) && with_edge(2, 3), "and evictions may finish before it");
}

void test_swap_missing_edges() {
  const SwapCase sc = build_swap();
  auto without = [&](size_t op, size_t dep) {
    std::vector<SimOp> ops = sc.ops;
    ops[op].deps.erase(std::remove(ops[op].deps.begin(), ops[op].deps.end(), dep), ops[op].deps.end());
    return ops;
  };
  check(count_orders(without(3, 0), kSwapStart) < 0, "without the D2H wait W99's sole copy can be overwritten");
  check(count_orders(without(4, 1), kSwapStart) < 0, "without the CPU wait a reused pinned span loses X");
  std::vector<SimOp> fresh = without(4, 1);
  fresh[4].writes = {{"fresh3", 7}};
  check(count_orders(fresh, kSwapStart) > 0, "an eviction to a fresh span needs no CPU wait");
}

// Random batches over a small arena against brute force: a batch waits exactly for the latest conflicting
// batch of the other lane that is neither completed nor already waited for.
void test_lane_random() {
  uint64_t state = 0x9e3779b97f4a7c15ull;
  auto rnd = [&]() {
    state ^= state << 13;
    state ^= state >> 7;
    state ^= state << 17;
    return state;
  };
  bool ok = true;
  for (int trial = 0; trial < 200 && ok; ++trial) {
    Lanes h;
    struct Batch {
      CopyLane lane;
      int seq;
      std::vector<ArenaAccess> acc;
    };
    std::vector<Batch> batches;
    int completed[2] = {0, 0}, waited[2] = {0, 0};
    for (int i = 0; i < 40 && ok; ++i) {
      const CopyLane lane = CopyLane(rnd() % 2);
      const size_t l = size_t(lane), o = 1 - l;
      if (rnd() % 5 == 0) {
        const int issued = h.issued(CopyLane(o));
        if (issued > completed[o]) {
          const int to = completed[o] + 1 + int(rnd() % size_t(issued - completed[o]));
          (void)h.complete(h.ticket(CopyLane(o), to));
          completed[o] = to;
        }
      }
      std::vector<ArenaAccess> acc;
      for (int k = 0, n = 1 + int(rnd() % 3); k < n; ++k) {
        acc.push_back({size_t(rnd() % 64), size_t(rnd() % 16), rnd() % 2 == 0});
      }
      int expect = 0;
      for (const Batch& b : batches) {
        if (size_t(b.lane) != o) continue;
        for (const ArenaAccess& a : acc) {
          for (const ArenaAccess& p : b.acc) {
            const bool meet = a.bytes && p.bytes && a.lo < p.lo + p.bytes && p.lo < a.lo + a.bytes;
            if (meet && (a.write || p.write)) expect = std::max(expect, b.seq);
          }
        }
      }
      if (expect <= std::max(completed[o], waited[l])) expect = 0;
      else waited[l] = expect;
      ok = ok && h.require(lane, acc) == expect;
      batches.push_back({lane, h.close(lane, acc).seq, acc});
    }
  }
  check(ok, "random batches wait exactly for the latest conflicting pending batch");
}

}  // namespace

int main() {
  test_assign_tiers();
  test_segments();
  test_index_queries();
  test_validator();
  test_tracker_multi_pass();
  test_ring_chunking_and_wraparound();
  test_ring_abort();
  test_ring_random();
  test_lane_waits();
  test_lane_deferred_work();
  test_lane_epochs_and_rollback();
  test_swap_orders();
  test_swap_missing_edges();
  test_lane_random();
  return flyx::test::finish("evict_schedule_test");
}
