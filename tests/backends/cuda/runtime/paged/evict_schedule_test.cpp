// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// A pass's evictions (backends/cuda/runtime/paged/evict_schedule.h): each one's first write step from the pass's
// writes into the bytes its object holds, Decision 3's tier route, segments of at least 64 MiB fenced at their
// earliest write, segments in flight across passes, and a phase switch's in-place swaps as TransferEngine's online
// batches
// (transfer_engine.h: cross-lane waits, deferred host work, recovery after a failure, every completion order of a
// sole-copy swap with a shared pinned span), on a backend whose completions the test decides.  No GPU.
#include "backends/cuda/runtime/paged/evict_schedule.h"
#include "backends/cuda/runtime/paged/transfer_engine.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#include "tests/common/check.h"

using flyx::test::check;
namespace paged = flyx::cuda::paged;
using paged::EvictClobber;
using paged::EvictSegment;
using paged::EvictTier;
using paged::StepSpan;
using paged::ArenaAccess;
using paged::FenceRef;
using paged::FenceStream;

namespace {

constexpr size_t MiB = size_t(1) << 20;

EvictClobber evict(int id, size_t offset_mib, size_t mib, int step, EvictTier tier = EvictTier::pinned) {
  return EvictClobber{id, offset_mib * MiB, mib * MiB, step, tier};
}

void test_assign_tiers() {
  std::vector<EvictClobber> c = {evict(1, 0, 40, 3), evict(2, 40, 30, 1), evict(3, 70, 20, 2), evict(4, 90, 8, 5)};
  const size_t used = paged::assign_evict_tiers(&c, 64 * MiB);
  // Earliest first: 2 (30, step 1) pinned, 3 (20, step 2) pinned, 1 (40, step 3) does not fit, 4 (8) fits.
  check(c[1].dst_tier == EvictTier::pinned && c[2].dst_tier == EvictTier::pinned, "the earliest writes go pinned");
  check(c[0].dst_tier == EvictTier::pageable, "an eviction past the pinned room goes pageable");
  check(c[3].dst_tier == EvictTier::pinned, "a later smaller one still fits the room");
  check(used == 58 * MiB, "the pinned bytes given out");
  check(paged::assign_evict_tiers(&c, 0) == 0 && c[1].dst_tier == EvictTier::pageable, "no pinned room: all pageable");
}

void test_segments() {
  // Pinned evictions of 16 MiB each, steps out of order, plus a pageable one.
  std::vector<EvictClobber> c = {
      evict(1, 0, 16, 4),   evict(2, 16, 16, 2),  evict(3, 32, 16, 2), evict(4, 48, 16, 7),
      evict(5, 64, 16, 1),  evict(6, 80, 16, 9),  evict(7, 96, 16, 9), evict(8, 112, 16, 3),
      evict(9, 128, 16, 12), evict(10, 400, 32, 5, EvictTier::pageable),
  };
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
  check(ids.size() == 10, "every eviction in one segment");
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
}

StepSpan step_write(int step, size_t lo_mib, size_t hi_mib) { return {lo_mib * MiB, hi_mib * MiB, step}; }

void test_first_write_steps() {
  // A pass whose carried buffers take [100, 300) at step 0, with two steps' workspaces above them.
  const std::vector<StepSpan> writes = {step_write(2, 300, 364), step_write(0, 100, 300), step_write(5, 340, 420)};
  // Objects where the pass before left them: 1 inside the carried buffers, 2 across their end into step 2's
  // workspace, 3 under both workspaces, 4 under step 5's alone, 5 past every write, 6 ending where the carried
  // buffers begin.
  std::vector<EvictClobber> c = {evict(1, 200, 64, 7), evict(2, 296, 8, 7),  evict(3, 300, 44, 7),
                                 evict(4, 364, 36, 7), evict(5, 420, 64, 7), evict(6, 50, 50, 7)};
  paged::set_first_write_steps(&c, writes, 9);
  check(c[0].first_write_step == 0, "an object inside the carried buffers is first written at step 0");
  check(c[1].first_write_step == 0 && c[2].first_write_step == 2, "the earliest of the writes that reach a slot");
  check(c[3].first_write_step == 5, "a slot only a later step reaches");
  check(c[4].first_write_step == 9 && c[5].first_write_step == 9, "a slot no write reaches: past the last step");

  // A long slot that starts first is found behind the shorter ones a write passes.
  std::vector<EvictClobber> wide = {evict(1, 20, 4, 7), evict(2, 0, 310, 7), evict(3, 40, 4, 7)};
  paged::set_first_write_steps(&wide, {step_write(3, 305, 308)}, 9);
  check(wide[1].first_write_step == 3 && wide[0].first_write_step == 9 && wide[2].first_write_step == 9,
        "overlapping slots: each by its own bytes");
  paged::set_first_write_steps(&wide, {}, 4);
  check(wide[0].first_write_step == 4 && wide[1].first_write_step == 4, "no writes: every slot past the last step");

  // Random disjoint slots and writes against brute force, and the segments built from them: no write reaches a
  // segment's bytes before its fence step.
  uint64_t state = 0x2545f4914f6cdd1dull;
  auto rnd = [&]() {
    state ^= state << 13;
    state ^= state >> 7;
    state ^= state << 17;
    return state;
  };
  bool exact = true, fenced = true;
  for (int trial = 0; trial < 200; ++trial) {
    std::vector<EvictClobber> slots;
    for (size_t at = rnd() % 8, id = 0; at < 480; ++id) {
      const size_t mib = 1 + rnd() % 24;
      const EvictTier tier = rnd() % 3 == 0 ? EvictTier::pageable : EvictTier::pinned;
      slots.push_back(evict(int(id), at, mib, int(rnd() % 12), tier));
      at += mib + rnd() % 6;
    }
    for (size_t i = slots.size(); i > 1; --i) std::swap(slots[i - 1], slots[rnd() % i]);
    std::vector<StepSpan> pass;
    for (int k = 0, n = int(rnd() % 40); k < n; ++k) {
      const size_t lo = rnd() % 500;
      pass.push_back(step_write(int(rnd() % 12), lo, lo + 1 + rnd() % 64));
    }
    paged::set_first_write_steps(&slots, pass, 12);
    for (const EvictClobber& s : slots) {
      int first = 12;
      for (const StepSpan& w : pass) {
        if (w.lo < s.slot_offset + s.slot_bytes && s.slot_offset < w.hi) first = std::min(first, w.step);
      }
      exact = exact && s.first_write_step == first;
    }
    paged::EvictGroupingParams grouping;
    grouping.min_segment_bytes = (size_t(1) + rnd() % 96) * MiB;
    for (const EvictSegment& seg : paged::build_evict_segments(slots, grouping)) {
      for (const paged::EvictRun& r : seg.runs) {
        for (const StepSpan& w : pass) fenced = fenced && !(w.lo < r.hi && r.lo < w.hi && w.step < seg.fence_step);
      }
    }
  }
  check(exact, "random slots and writes: each slot's first write step is the earliest write that meets it");
  check(fenced, "random slots and writes: no segment is written before its fence");
}

void test_tracker_multi_pass() {
  paged::EvictFenceTracker t;
  const auto pass1 = paged::build_evict_segments({evict(1, 0, 64, 2), evict(2, 64, 64, 4)});
  const uint64_t e1 = t.arm(pass1);
  check(t.pending_count() == 2, "pass 1 armed");
  // Pass 2 evicts object 1 again (reloaded in between) from other slot bytes, and object 3.
  const auto pass2 = paged::build_evict_segments({evict(1, 256, 64, 1), evict(3, 0, 64, 3)});
  const uint64_t e2 = t.arm(pass2);
  check(e2 == e1 + 1 && t.pending_count() == 4, "pass 2 re-arms beside pass 1");
  auto p1 = t.pending_for_object(1);
  check(p1.size() == 2 && p1[0].epoch == e1 && p1[1].epoch == e2, "object 1 waits on both passes' segments");
  check(t.pending_overlapping(10 * MiB, 11 * MiB).size() == 2, "bytes [0,64) pending in both passes");
  check(!t.complete({e2, 7}), "an unknown segment index is refused");
  check(!t.complete({99, 0}), "an unknown pass is refused");
  check(t.complete({e1, 0}), "pass 1's first segment completes");
  check(!t.complete({e1, 0}), "a completion seen twice is refused");
  p1 = t.pending_for_object(1);
  check(p1.size() == 1 && p1[0].epoch == e2, "only pass 2's segment holds object 1 now");
  check(t.complete({e1, 1}) && t.pending_count() == 2, "pass 1 done: pass 2's pending");
  check(!t.complete({e1, 1}), "a stale completion of a retired pass is refused");
  check(t.pending_overlapping(10 * MiB, 11 * MiB).size() == 1, "only pass 2 still reads [0,64)");
  check(t.complete({e2, 0}) && t.complete({e2, 1}) && t.pending_count() == 0, "pass 2 done: nothing pending");
  check(t.arm({}) == e2 + 1 && t.pending_count() == 0, "a pass with no evictions arms nothing");
  check(t.pending_for_object(1).empty(), "no pending host reads");
}

// ---- In-place swaps: TransferEngine's online batches ----

constexpr FenceStream kH2d = FenceStream::kH2DCritical;
constexpr FenceStream kD2h = FenceStream::kD2H;

// A device whose copies complete when the test says (complete), or when the engine blocks for one (wait_progress).
class ManualDevice final : public paged::TransferBackend {
 public:
  std::vector<std::pair<FenceStream, FenceRef>> waits;  // (waiter, token) stream waits made
  uint32_t completed[paged::kFenceStreamCount] = {};
  uint32_t issued[paged::kFenceStreamCount] = {};
  void stream_wait(FenceStream waiter, FenceRef token) override { waits.push_back({waiter, token}); }
  void enqueue_custom(FenceStream stream, const paged::CustomCopy& work, FenceRef token) override {
    if (work) work(nullptr);
    issued[size_t(stream)] = token.seq;
  }
  bool done(FenceRef token) override { return token.seq <= completed[size_t(token.stream)]; }
  void wait_progress(FenceRef hint) override { finish(hint); }
  void sync_stream(FenceStream s) override { completed[size_t(s)] = issued[size_t(s)]; }
  void finish(FenceRef t) {
    if (t.valid()) completed[size_t(t.stream)] = std::max(completed[size_t(t.stream)], t.seq);
  }
};

// The old tracker's questions, asked of the engine: which batch of the other lane a batch must wait for (0: none),
// the work a completion makes due.
struct Lanes {
  ManualDevice dev;
  paged::TransferEngine engine{dev};
  std::vector<std::string> log;  // deferred work run, in order

  int require(FenceStream lane, const std::vector<ArenaAccess>& acc) {
    const size_t before = dev.waits.size();
    engine.order_batch(lane, acc);
    if (dev.waits.size() == before) return 0;
    check(dev.waits.size() == before + 1 && dev.waits.back().first == lane, "one wait, on the batch's own lane");
    return int(dev.waits.back().second.seq);
  }
  FenceRef close(FenceStream lane, const std::vector<ArenaAccess>& acc) { return engine.close_batch(lane, acc); }
  bool defer(FenceRef t, const std::string& work, bool on_recover = false) {
    try {
      engine.defer(t, [this, work] { log.push_back(work); }, on_recover);
      return true;
    } catch (const std::logic_error&) {
      return false;
    }
  }
  // The device finished `t` (and its lane's earlier batches): the work that ran.
  std::vector<std::string> complete(FenceRef t) {
    const size_t before = log.size();
    dev.finish(t);
    engine.pump();
    return std::vector<std::string>(log.begin() + std::ptrdiff_t(before), log.end());
  }
  FenceRef ticket(FenceStream lane, int seq) const { return seq > 0 ? FenceRef{lane, uint32_t(seq)} : FenceRef{}; }
  int issued(FenceStream lane) const { return int(engine.last_batch(lane).seq); }
  int deferred_through(FenceStream lane, int seq) const { return int(engine.deferred_through(lane, ticket(lane, seq)).seq); }
  // Some batch of either lane still has deferred work.
  bool work_left() const {
    return engine.deferred_through(kH2d, {kH2d, ~uint32_t(0)}).valid() ||
           engine.deferred_through(kD2h, {kD2h, ~uint32_t(0)}).valid();
  }
};

void test_lane_waits() {
  Lanes h;
  // d2h batch 1 reads [0, 16) (an eviction source); h2d batch 1 writes [16, 32) (an unrelated promotion).
  check(h.require(kD2h, {{0, 16 * MiB, false}}) == 0, "nothing pending: no wait");
  const FenceRef d1 = h.close(kD2h, {{0, 16 * MiB, false}});
  check(h.require(kH2d, {{16 * MiB, 16 * MiB, true}}) == 0, "a write beside a pending read does not wait");
  const FenceRef h1 = h.close(kH2d, {{16 * MiB, 16 * MiB, true}});
  check(d1.seq == 1 && h1.seq == 1, "per-lane sequence numbers from 1");
  // A write into the eviction's source waits for it (write after read); a read of it does not (read after read).
  check(h.require(kH2d, {{0, MiB, false}}) == 0, "a read beside a pending read does not wait");
  check(h.require(kH2d, {{8 * MiB, 16 * MiB, true}}) == 1, "a write over a pending D2H source waits for it");
  check(h.require(kH2d, {{4 * MiB, MiB, true}}) == 0, "the lane already waits for it: no second wait");
  (void)h.close(kH2d, {{8 * MiB, 16 * MiB, true}});
  // Read after write across lanes: a D2H reading bytes an h2d batch wrote waits for that batch, the latest one.
  check(h.require(kD2h, {{20 * MiB, MiB, false}}) == 2, "a read of pending h2d writes waits for the latest");
  (void)h.close(kD2h, {{20 * MiB, MiB, false}});
  check(h.require(kD2h, {{17 * MiB, MiB, false}}) == 0, "the d2h lane already waits past batch 1");
  // Once a batch completed, conflicts with it cost no wait.
  (void)h.complete(h.ticket(kD2h, 2));
  check(h.require(kH2d, {{0, 32 * MiB, true}}) == 0, "a completed batch costs no wait");
  check(h.require(kH2d, {{0, 0, true}}) == 0, "an empty access waits for nothing");
  // Write after write across lanes.
  Lanes w;
  (void)w.close(kH2d, {{0, MiB, true}});
  check(w.require(kD2h, {{0, MiB, true}}) == 1, "a write after a pending write waits for it");
  bool refused = false;
  try {
    w.engine.order_batch(FenceStream::kH2DBackground, {{0, MiB, true}});
  } catch (const std::invalid_argument&) {
    refused = true;
  }
  check(refused, "online batches only on the critical and d2h lanes");
}

void test_lane_deferred_work() {
  Lanes h;
  const FenceRef h1 = h.close(kH2d, {{0, MiB, true}});
  check(h.defer(h1, "release P0"), "work deferred to a pending batch");
  const FenceRef d1 = h.close(kD2h, {{MiB, MiB, false}});
  check(h.defer(d1, "publish W99"), "and to the other lane's");
  const FenceRef h2 = h.close(kH2d, {{2 * MiB, MiB, true}});
  check(h.defer(h2, "release P1"), "a later batch's work");
  check(h.deferred_through(kH2d, 1) == 1 && h.deferred_through(kH2d, 0) == 0,
        "the latest batch with work at or before a mark: earlier waves only");
  // Completion of one lane releases nothing of the other.
  auto due = h.complete(d1);
  check(due == std::vector<std::string>{"publish W99"}, "a D2H completion publishes its eviction only");
  // Out of order across lanes, in order within one: completing h2d batch 2 covers batch 1.
  due = h.complete(h2);
  check((due == std::vector<std::string>{"release P0", "release P1"}), "a lane's completion covers its earlier batches");
  check(h.complete(h1).empty(), "an already covered ticket retires nothing");
  check(!h.defer(h1, "late"), "work cannot be deferred to a completed batch");
  check(!h.defer(h.ticket(kH2d, 9), "future"), "nor to a batch not issued");
  check(!h.work_left(), "nothing left");
  // A blocking wait retires through its batch only, and a sync drains its lane.
  const FenceRef h3 = h.close(kH2d, {{0, MiB, true}});
  (void)h.defer(h3, "release P3");
  const FenceRef h4 = h.close(kH2d, {{MiB, MiB, true}});
  (void)h.defer(h4, "release P4");
  h.engine.wait(h3);
  check(h.log.back() == "release P3" && h.deferred_through(kH2d, int(h4.seq)) == int(h4.seq),
        "wait: its batch's work, not the later one's");
  h.engine.settle();
  check(h.log.back() == "release P4" && !h.work_left(), "settle: every batch's work");
}

void test_lane_recover() {
  Lanes h;
  const FenceRef h1 = h.close(kH2d, {{0, MiB, true}});
  (void)h.defer(h1, "release P0");  // a promotion's source: kept after a failure
  const FenceRef d1 = h.close(kD2h, {{0, MiB, false}});
  (void)h.defer(d1, "publish W99", /*on_recover=*/true);  // an eviction's host copy: published once verified
  const FenceRef d2 = h.close(kD2h, {{2 * MiB, MiB, false}});
  (void)h.defer(d2, "publish W5", /*on_recover=*/true);
  // A failure: the device finished d1 only (h1 and d2 report an error), and the engine has not polled.
  h.dev.finish(d1);
  h.engine.recover();
  check(h.log == std::vector<std::string>{"publish W99"}, "recover: only verified work that survives a failure");
  check(!h.work_left(), "recover: the rest is forgotten");
  // The forgotten batches order nothing: a write over h1's bytes, a read of d2's, wait for no one.
  check(h.require(kD2h, {{0, MiB, true}}) == 0 && h.require(kH2d, {{2 * MiB, MiB, true}}) == 0,
        "recover: forgotten batches cost no wait");
  const FenceRef n1 = h.close(kH2d, {{0, MiB, true}});
  check(n1.seq > h1.seq, "recover: numbers go on (a stale completion cannot retire a new batch)");
  check(h.require(kD2h, {{0, MiB, false}}) == int(n1.seq), "recover: the new batch's conflicts are kept");
  (void)h.defer(n1, "release Q");
  check(h.complete(n1) == std::vector<std::string>{"release Q"}, "recover: the new batch completes normally");
}

// Every completion order of copies on the two FIFO lanes, with the waits the tracker asked for, checking each read
// against the value its program order expects.  `deps[i]`: ops op i waits for (cross-lane waits, CPU waits).
struct SimOp {
  FenceStream lane;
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
    sc.cpu_wait[op] = h.deferred_through(kH2d, h2d_before_wave);
    if (sc.cpu_wait[op])
      for (const std::string& span : h.complete(h.ticket(kH2d, sc.cpu_wait[op]))) free_spans.insert(span);
    sc.device_wait[op] = h.require(kD2h, {{lo, slot, false}});
    (void)h.defer(h.close(kD2h, {{lo, slot, false}}), published);
  };
  auto promote = [&](size_t op, size_t lo, const std::string& source) {
    sc.device_wait[op] = h.require(kH2d, {{lo, slot, true}});
    (void)h.defer(h.close(kH2d, {{lo, slot, true}}), source);
  };
  int before = h.issued(kH2d);
  evict(0, A, "W99 valid", before);
  before = h.issued(kH2d);
  promote(1, B, "PX");
  evict(2, C, "W5 valid", before);
  before = h.issued(kH2d);
  promote(3, A, "P0");
  const bool px_free_before = free_spans.count("PX") == 1;
  evict(4, E, "W7 valid", before);
  sc.px_reused = !px_free_before && free_spans.count("PX") == 1 && free_spans.count("P0") == 0;
  const std::string d3_dst = sc.px_reused ? "PX" : "fresh3";

  sc.ops = {
      {kD2h, {{"A", 99}}, {{"S", 99}}, {}},
      {kH2d, {{"PX", 'X'}}, {{"B", 'X'}}, {}},
      {kD2h, {{"C", 5}}, {{"fresh2", 5}}, {}},
      {kH2d, {{"P0", 0}}, {{"A", 0}}, {}},
      {kD2h, {{"E", 7}}, {{d3_dst, 7}}, {}},
  };
  // A device wait names the other lane's batch; a CPU wait an h2d batch (the batch numbers of these ops).
  const size_t d2h_op[] = {0, 0, 2, 4}, h2d_op[] = {0, 1, 3};
  for (size_t op = 0; op < 5; ++op) {
    if (sc.device_wait[op]) {
      sc.ops[op].deps.push_back(sc.ops[op].lane == kH2d ? d2h_op[sc.device_wait[op]]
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
      FenceStream lane;
      int seq;
      std::vector<ArenaAccess> acc;
    };
    std::vector<Batch> batches;
    int completed[2] = {0, 0}, waited[2] = {0, 0};
    for (int i = 0; i < 40 && ok; ++i) {
      const size_t l = size_t(rnd() % 2), o = 1 - l;
      const FenceStream lane = l == 0 ? kH2d : kD2h, other = o == 0 ? kH2d : kD2h;
      if (rnd() % 5 == 0) {
        const int issued = h.issued(other);
        if (issued > completed[o]) {
          const int to = completed[o] + 1 + int(rnd() % size_t(issued - completed[o]));
          (void)h.complete(h.ticket(other, to));
          completed[o] = to;
        }
      }
      std::vector<ArenaAccess> acc;
      for (int k = 0, n = 1 + int(rnd() % 3); k < n; ++k) {
        acc.push_back({size_t(rnd() % 64), size_t(rnd() % 16), rnd() % 2 == 0});
      }
      int expect = 0;
      for (const Batch& b : batches) {
        if (b.lane != other) continue;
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
      batches.push_back({lane, int(h.close(lane, acc).seq), acc});
    }
  }
  check(ok, "random batches wait exactly for the latest conflicting pending batch");
}

}  // namespace

int main() {
  test_assign_tiers();
  test_segments();
  test_index_queries();
  test_first_write_steps();
  test_tracker_multi_pass();
  test_lane_waits();
  test_lane_deferred_work();
  test_lane_recover();
  test_swap_orders();
  test_swap_missing_edges();
  test_lane_random();
  return flyx::test::finish("evict_schedule_test");
}
