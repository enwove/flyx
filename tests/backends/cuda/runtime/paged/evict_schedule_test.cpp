// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// A pass's evictions (backends/cuda/runtime/paged/evict_schedule.h): Decision 3's tier route, segments of at least
// 64 MiB fenced at their earliest write, the translate-time fence check (early writes, unwaited preloads and host
// reads), segments in flight across passes, and the 4 x 16 MiB pageable staging ring (chunking, wraparound, in-order
// events, abort and drain).  No GPU.
#include "backends/cuda/runtime/paged/evict_schedule.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <set>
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
  return flyx::test::finish("evict_schedule_test");
}
