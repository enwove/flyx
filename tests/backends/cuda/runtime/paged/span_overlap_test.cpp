// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The paged runtime's span-overlap indexes (backends/cuda/runtime/paged/span_overlap.h) against the scans they
// replace, on random spans that include empty and wrapped ones, shared endpoints, self spans, repeated keys and
// unsorted input: prepare_tail_decode_preload's per-slot questions, the release/pull check of translate_plan, the
// phase-0 validity and high-zone collision checks.  Then old vs new time at a 40-layer x 256-expert plan's size.
// No GPU.
#include "backends/cuda/runtime/paged/span_overlap.h"
#include "backends/cuda/runtime/paged/transfer_schedule.h"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <random>
#include <vector>

#include "tests/common/check.h"

using flyx::test::check;
namespace paged = flyx::cuda::paged;
using paged::KeyedSpanAnyIndex;
using paged::KeyedSpanOverlapExcept;
using paged::SpanAnyIndex;
using paged::SpanOverlapCounter;
using paged::SpanRange;
using paged::StepSpan;
using paged::TailSlotOverlap;
using paged::TailSlotSpan;

namespace {

constexpr size_t kNoArena = ~size_t(0);

// The loops of prepare_tail_decode_preload before span_overlap.h, verbatim up to names.
std::vector<TailSlotOverlap> tail_scan(const std::vector<TailSlotSpan>& slots, const std::vector<SpanRange>& promoted,
                                       const std::vector<TailSlotSpan>& residents, const std::vector<StepSpan>& touches,
                                       const std::vector<StepSpan>& wb_touches) {
  std::vector<TailSlotOverlap> out(slots.size());
  for (size_t i = 0; i < slots.size(); ++i) {
    const TailSlotSpan& slot = slots[i];
    const size_t slo = slot.offset, shi = slot.offset + slot.bytes;
    for (const auto& pr : promoted) {
      if (slo < pr.hi && pr.lo < shi) {
        out[i].promoted = true;
        break;
      }
    }
    for (const auto& pr : residents) {
      if (pr.tid == slot.tid && pr.offset == slot.offset) continue;
      if (slo < pr.offset + pr.bytes && pr.offset < shi) {
        out[i].collides_other_res = true;
        break;
      }
    }
    int last_touch = -1;
    for (const auto& t : touches) {
      if (slo < t.hi && t.lo < shi && t.step > last_touch) last_touch = t.step;
    }
    int last_wb = -1;
    for (const auto& w : wb_touches) {
      if (slo < w.hi && w.lo < shi && w.step > last_wb) last_wb = w.step;
    }
    out[i].last_touch = last_touch;
    out[i].last_wb = last_wb;
  }
  return out;
}

// The same loops timed as they ran: a slot stops at its first promoted or colliding span and then skips the touches.
size_t tail_scan_as_before(const std::vector<TailSlotSpan>& slots, const std::vector<SpanRange>& promoted,
                           const std::vector<TailSlotSpan>& residents, const std::vector<StepSpan>& touches,
                           const std::vector<StepSpan>& wb_touches) {
  size_t sum = 0;
  for (const TailSlotSpan& slot : slots) {
    const size_t slo = slot.offset, shi = slot.offset + slot.bytes;
    bool promoted_in_pass = false;
    for (const auto& pr : promoted) {
      if (slo < pr.hi && pr.lo < shi) {
        promoted_in_pass = true;
        break;
      }
    }
    if (promoted_in_pass) continue;
    bool collides_other_res = false;
    for (const auto& pr : residents) {
      if (pr.tid == slot.tid && pr.offset == slot.offset) continue;
      if (slo < pr.offset + pr.bytes && pr.offset < shi) {
        collides_other_res = true;
        break;
      }
    }
    if (collides_other_res) continue;
    int last_touch = -1;
    for (const auto& t : touches) {
      if (slo < t.hi && t.lo < shi && t.step > last_touch) last_touch = t.step;
    }
    int last_wb = -1;
    for (const auto& w : wb_touches) {
      if (slo < w.hi && w.lo < shi && w.step > last_wb) last_wb = w.step;
    }
    sum += size_t(last_touch + 1) + size_t(last_wb + 1);
  }
  return sum;
}

struct Piece {
  int object = 0;
  size_t offset = 0;
  size_t bytes = 0;
  size_t arena_offset = kNoArena;
};

// translate_plan's pairwise (release, pull_for_next) scan: true where it throws.
template <class Active>
bool release_pull_scan(const std::vector<Piece>& releases, const std::vector<Piece>& pulls, size_t gran,
                       Active&& active) {
  for (const auto& r : releases) {
    if (r.bytes == 0 || !active(r.object)) continue;
    for (const auto& p : pulls) {
      if (p.bytes == 0 || !active(p.object)) continue;
      if (r.arena_offset != kNoArena && p.arena_offset != kNoArena) {
        if (r.arena_offset < p.arena_offset + p.bytes && p.arena_offset < r.arena_offset + r.bytes) return true;
        continue;
      }
      if (p.object != r.object) continue;
      const size_t rg0 = r.offset / gran, rg1 = (r.offset + r.bytes + gran - 1) / gran;
      const size_t pg0 = p.offset / gran, pg1 = (p.offset + p.bytes + gran - 1) / gran;
      if (rg0 < pg1 && pg0 < rg1) return true;
    }
  }
  return false;
}

// Coordinates from a small range (many shared endpoints), sometimes near SIZE_MAX (wrapped hi = lo + bytes).
struct Gen {
  std::mt19937_64 rng;
  size_t span_range = 64;
  explicit Gen(uint64_t seed) : rng(seed) {}
  size_t below(size_t n) { return size_t(rng() % n); }
  size_t coord() {
    if (below(64) == 0) return std::numeric_limits<size_t>::max() - below(8);
    return below(span_range);
  }
  size_t len() {
    const size_t r = below(10);
    if (r == 0) return 0;
    if (r == 1) return below(span_range * 2);
    if (r == 2 && below(4) == 0) return std::numeric_limits<size_t>::max() - below(8);
    return 1 + below(8);
  }
  SpanRange span() {
    const size_t lo = coord();
    if (below(16) == 0) return {lo, coord()};  // arbitrary (possibly lo > hi)
    return {lo, lo + len()};
  }
  StepSpan step_span() {
    const SpanRange s = span();
    return {s.lo, s.hi, int(below(12)) - 3};  // steps -3..8, so some never beat the -1 floor
  }
  TailSlotSpan slot(int n_tids) {
    const size_t off = coord();
    return {int(below(size_t(n_tids))) - (below(32) == 0 ? 2 : 0), off, len()};
  }
};

bool same(const TailSlotOverlap& a, const TailSlotOverlap& b) {
  return a.promoted == b.promoted && a.collides_other_res == b.collides_other_res && a.last_touch == b.last_touch &&
         a.last_wb == b.last_wb;
}

void fuzz_tail(size_t cases) {
  size_t mismatches = 0;
  size_t promoted_hits = 0, collide_hits = 0, touch_hits = 0;
  for (size_t c = 0; c < cases; ++c) {
    Gen g(0x7a11ull * 1000003ull + c);
    g.span_range = 8 + g.below(200);
    const int n_tids = 1 + int(g.below(12));
    std::vector<TailSlotSpan> slots(g.below(40));
    for (auto& s : slots) s = g.slot(n_tids);
    std::vector<TailSlotSpan> residents(g.below(30));
    for (auto& r : residents) r = g.slot(n_tids);
    // Self spans: residents sitting exactly on a slot (same tid and offset), some with another size.
    for (size_t k = 0; k < slots.size() && !slots.empty(); k += 1 + g.below(4)) {
      TailSlotSpan r = slots[k];
      if (g.below(3) == 0) r.bytes = g.len();
      residents.insert(residents.begin() + ptrdiff_t(g.below(residents.size() + 1)), r);
    }
    std::vector<SpanRange> promoted(g.below(6));
    for (auto& p : promoted) p = g.span();
    std::vector<StepSpan> touches(g.below(60));
    for (auto& t : touches) t = g.step_span();
    std::vector<StepSpan> wb(g.below(20));
    for (auto& w : wb) w = g.step_span();
    const auto want = tail_scan(slots, promoted, residents, touches, wb);
    const auto got = paged::tail_slot_overlaps(slots, promoted, residents, touches, wb);
    check(got.size() == want.size(), "tail_slot_overlaps answers every slot");
    for (size_t i = 0; i < want.size(); ++i) {
      if (!same(got[i], want[i])) {
        if (mismatches < 5) {
          std::fprintf(stderr,
                       "case %zu slot %zu [%zu,+%zu) tid %d: scan {%d %d %d %d} index {%d %d %d %d}\n", c, i,
                       slots[i].offset, slots[i].bytes, slots[i].tid, want[i].promoted, want[i].collides_other_res,
                       want[i].last_touch, want[i].last_wb, got[i].promoted, got[i].collides_other_res,
                       got[i].last_touch, got[i].last_wb);
        }
        ++mismatches;
      }
      promoted_hits += want[i].promoted;
      collide_hits += want[i].collides_other_res;
      touch_hits += want[i].last_touch >= 0;
    }
  }
  std::printf("tail_slot_overlaps: %zu random cases, %zu mismatches (promoted %zu, collides %zu, touched %zu)\n",
              cases, mismatches, promoted_hits, collide_hits, touch_hits);
  check(mismatches == 0, "tail_slot_overlaps matches the per-slot scans on every random case");
  check(promoted_hits > 0 && collide_hits > 0 && touch_hits > 0, "the random cases reach every answer");
}

void fuzz_indexes(size_t cases) {
  size_t mismatches = 0;
  for (size_t c = 0; c < cases; ++c) {
    Gen g(0x1d70ull + c * 7919ull);
    g.span_range = 4 + g.below(100);
    std::vector<KeyedSpanOverlapExcept::Item> items(g.below(40));
    std::vector<KeyedSpanAnyIndex<int>::Item> keyed(items.size());
    std::vector<SpanRange> spans(items.size());
    for (size_t i = 0; i < items.size(); ++i) {
      const SpanRange s = g.span();
      const int key = int(g.below(6)) - 1;
      items[i] = {key, s.lo, s.hi};
      keyed[i] = {key, s.lo, s.hi};
      spans[i] = s;
    }
    const SpanOverlapCounter counter(spans);
    const SpanAnyIndex any_index(spans);
    const KeyedSpanAnyIndex<int> keyed_index(keyed);
    const KeyedSpanOverlapExcept except_index(items);
    for (int q = 0; q < 40; ++q) {
      const SpanRange qs = g.span();
      const int key = int(g.below(6)) - 1;
      const size_t probe_lo = g.coord();
      size_t want_count = 0;
      bool want_keyed = false, want_other = false, want_other_lo = false;
      for (const auto& it : items) {
        const bool ov = it.lo < qs.hi && qs.lo < it.hi;
        want_count += ov;
        if (ov && it.key == key) want_keyed = true;
        if (ov && it.key != key) want_other = true;
        if (ov && !(it.key == key && it.lo == probe_lo)) want_other_lo = true;
      }
      mismatches += counter.count(qs.lo, qs.hi) != want_count;
      mismatches += any_index.any(qs.lo, qs.hi) != (want_count > 0);
      mismatches += keyed_index.any(key, qs.lo, qs.hi) != want_keyed;
      mismatches += except_index.any_other(key, qs.lo, qs.hi, [](const auto&) { return true; }) != want_other;
      mismatches += except_index.any_other(key, qs.lo, qs.hi,
                                           [&](const auto& it) { return it.lo == probe_lo; }) != want_other_lo;
    }
    // max_overlapping_step against a scan with a floor other than -1 too.
    std::vector<StepSpan> steps(g.below(50));
    for (auto& s : steps) s = g.step_span();
    std::vector<SpanRange> queries(g.below(30));
    for (auto& q : queries) q = g.span();
    const int floor = int(g.below(4)) - 2;
    const auto got = paged::max_overlapping_step(steps, queries, floor);
    for (size_t i = 0; i < queries.size(); ++i) {
      int want = floor;
      for (const auto& s : steps) {
        if (queries[i].lo < s.hi && s.lo < queries[i].hi && s.step > want) want = s.step;
      }
      mismatches += got[i] != want;
    }
  }
  std::printf("span indexes: %zu random cases, %zu mismatches\n", cases, mismatches);
  check(mismatches == 0, "every span index matches its scan");
}

void fuzz_release_pull(size_t cases) {
  size_t mismatches = 0, conflicts = 0;
  for (size_t c = 0; c < cases; ++c) {
    Gen g(0x9e1ull + c * 104729ull);
    g.span_range = 16 + g.below(400);
    const size_t gran = size_t(1) << g.below(6);
    const int n_obj = 1 + int(g.below(8));
    std::vector<uint8_t> active(size_t(n_obj), 1);
    for (auto& a : active) a = g.below(5) != 0;
    auto piece = [&] {
      Piece p;
      p.object = int(g.below(size_t(n_obj)));
      p.offset = g.below(g.span_range);
      p.bytes = g.below(6) == 0 ? 0 : 1 + g.below(gran * 3);
      if (g.below(2) == 0) p.arena_offset = g.below(g.span_range);
      return p;
    };
    std::vector<Piece> releases(g.below(12)), pulls(g.below(12));
    for (auto& r : releases) r = piece();
    for (auto& p : pulls) p = piece();
    auto is_active = [&](int obj) { return obj >= 0 && active[size_t(obj)] != 0; };
    const bool want = release_pull_scan(releases, pulls, gran, is_active);
    const bool got = paged::release_overlaps_pull(releases, pulls, gran, kNoArena, is_active);
    mismatches += want != got;
    conflicts += want;
  }
  std::printf("release_overlaps_pull: %zu random steps, %zu with an overlapping pair, %zu mismatches\n", cases,
              conflicts, mismatches);
  check(mismatches == 0, "release_overlaps_pull matches the pairwise scan");
  check(conflicts > cases / 10 && conflicts < cases - cases / 10, "the random steps both pass and fail the check");
}

// The tail preload's questions at a real plan's size: ~7,000 decode slots, ~5,000 phase-0 pool residents and
// ~10,000 arena touches over 40 layers' steps.  `collide_share` of the slots sit under a resident (skipped early by the
// old loop); the rest are scanned against every touch.
void bench_tail(double collide_share) {
  std::mt19937_64 rng(42);
  constexpr size_t kSlots = 7000, kRes = 5000, kTouches = 10000, kWb = 2000, kPromoted = 200;
  constexpr size_t kMiB = size_t(1) << 20;
  const size_t arena = size_t(64) << 30;
  auto rnd = [&](size_t n) { return size_t(rng() % n); };
  std::vector<TailSlotSpan> slots;
  size_t off = size_t(1) << 30;
  for (size_t i = 0; i < kSlots; ++i) {
    const size_t bytes = (1 + rnd(8)) * kMiB;
    slots.push_back({int(i), off, bytes});
    off += bytes + rnd(2) * kMiB;
  }
  // Residents sit in the slots' address range at the chosen share, the others past every slot.
  std::vector<TailSlotSpan> residents;
  const size_t past_slots = off + kMiB;
  size_t res_off = past_slots;
  for (size_t i = 0; i < kRes; ++i) {
    const size_t bytes = (1 + rnd(8)) * kMiB;
    if (double(rnd(1000)) < collide_share * 1000.0) {
      const TailSlotSpan& under = slots[rnd(kSlots)];
      residents.push_back({int(kSlots + i), under.offset, bytes});
    } else {
      residents.push_back({int(kSlots + i), res_off, bytes});
      res_off += bytes;
    }
  }
  std::vector<StepSpan> touches, wb;
  for (size_t i = 0; i < kTouches; ++i) {
    const size_t lo = rnd(arena / kMiB) * kMiB;
    touches.push_back({lo, lo + (1 + rnd(64)) * kMiB, int(rnd(160))});
  }
  for (size_t i = 0; i < kWb; ++i) {
    const size_t lo = rnd(arena / kMiB) * kMiB;
    wb.push_back({lo, lo + (1 + rnd(16)) * kMiB, int(rnd(160))});
  }
  std::vector<SpanRange> promoted;
  for (size_t i = 0; i < kPromoted; ++i) {
    const size_t lo = rnd(arena / kMiB) * kMiB;
    promoted.push_back({lo, lo + (1 + rnd(8)) * kMiB});
  }
  using Clock = std::chrono::steady_clock;
  auto ms = [](Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
  };
  const auto t0 = Clock::now();
  const size_t sink = tail_scan_as_before(slots, promoted, residents, touches, wb);
  const auto t1 = Clock::now();
  std::vector<TailSlotOverlap> got;
  constexpr int kReps = 5;
  for (int r = 0; r < kReps; ++r) got = paged::tail_slot_overlaps(slots, promoted, residents, touches, wb);
  const auto t2 = Clock::now();
  const auto want = tail_scan(slots, promoted, residents, touches, wb);
  size_t mismatches = 0, skipped = 0;
  for (size_t i = 0; i < want.size(); ++i) {
    mismatches += !same(got[i], want[i]);
    skipped += want[i].promoted || want[i].collides_other_res;
  }
  const double old_ms = ms(t0, t1), new_ms = ms(t1, t2) / kReps;
  std::printf("bench tail preload (%zu slots, %zu skipped early; %zu residents x %zu touches + %zu wb + %zu promoted): "
              "old loop %.2f ms, index %.3f ms (%.0fx), %zu mismatches (%zu)\n",
              kSlots, skipped, kRes, kTouches, kWb, kPromoted, old_ms, new_ms, new_ms > 0 ? old_ms / new_ms : 0.0,
              mismatches, sink);
  check(mismatches == 0, "the indexed tail preload matches the scan at plan size");
}

// translate_plan's release/pull check on 160 steps that each release and pull 256 expert groups (in the arena).
void bench_release_pull() {
  std::mt19937_64 rng(7);
  constexpr size_t kSteps = 160, kPieces = 256;
  constexpr size_t kMiB = size_t(1) << 20;
  std::vector<std::vector<Piece>> rel(kSteps), pull(kSteps);
  for (size_t s = 0; s < kSteps; ++s) {
    const size_t base_r = (s % 2) * kPieces * 8 * kMiB;
    const size_t base_p = ((s + 1) % 2) * kPieces * 8 * kMiB;
    for (size_t k = 0; k < kPieces; ++k) {
      rel[s].push_back({int(s * kPieces + k), 0, 7 * kMiB, base_r + k * 8 * kMiB});
      pull[s].push_back({int((s + 1) * kPieces + k), 0, 7 * kMiB, base_p + k * 8 * kMiB});
    }
  }
  auto active = [](int) { return true; };
  using Clock = std::chrono::steady_clock;
  const auto t0 = Clock::now();
  size_t want = 0, got = 0;
  for (size_t s = 0; s < kSteps; ++s) want += release_pull_scan(rel[s], pull[s], 2 * kMiB, active);
  const auto t1 = Clock::now();
  for (size_t s = 0; s < kSteps; ++s) got += paged::release_overlaps_pull(rel[s], pull[s], 2 * kMiB, kNoArena, active);
  const auto t2 = Clock::now();
  const double old_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
  const double new_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();
  std::printf("bench release/pull (%zu steps x %zu releases x %zu pulls): scan %.2f ms, index %.3f ms\n", kSteps,
              kPieces, kPieces, old_ms, new_ms);
  check(want == 0 && got == 0, "a valid plan has no overlapping release and pull");
}

// A byte-by-byte scoreboard is the oracle. Two independent FIFOs can reuse a
// slot immediately when its last reader is already covered by an earlier wait.
void check_pass_fences() {
  struct Range {
    size_t arena_offset, bytes;
  };
  struct Step {
    size_t workspace_arena_offset = kNoArena, workspace_bytes = 0;
    std::vector<Range> allocate, pull_for_next, release, write_back;
  };
  struct Lists {
    int workspace_object = 0;
    std::vector<Step> steps;
  };
  std::mt19937 rng(42);
  auto range = [&]() -> Range { return {rng() % 48u, rng() % 17u}; };
  bool correct = true;
  for (int pass = 0; pass < 100; ++pass) {
    Lists lists;
    lists.steps.resize(128);
    for (Step& step : lists.steps) {
      const Range ws = range();
      step.workspace_arena_offset = ws.arena_offset;
      step.workspace_bytes = ws.bytes;
      for (unsigned i = 0, n = rng() % 5; i < n; ++i) {
        step.allocate.push_back(range());
        step.release.push_back(range());
        step.pull_for_next.push_back(range());
      }
      if (rng() % 3 == 0) step.write_back.push_back(range());
    }
    lists.steps[1].write_back = {{kNoArena, 1}};
    lists.steps[2].allocate = {{63, 1}};
    lists.steps[3].release = {{kNoArena, 1}};
    const auto fences = paged::compile_arena_fences(lists);
    std::vector<int> compute(64, -1), copy(64, -1);
    int waited_compute = -1, waited_copy = -1;
    for (size_t i = 0; i < lists.steps.size(); ++i) {
      const auto& step = lists.steps[i];
      const auto& f = fences[i];
      int c = -1, d = -1;
      for (Range p : step.pull_for_next)
        for (size_t j = 0; j < p.bytes; ++j) c = std::max(c, compute[p.arena_offset + j]);
      for (Range p : step.allocate)
        for (size_t j = 0; j < p.bytes; ++j) d = std::max(d, copy[p.arena_offset + j]);
      for (size_t j = 0; j < step.workspace_bytes; ++j) {
        const size_t k = step.workspace_arena_offset + j;
        d = std::max(d, copy[k]);
        compute[k] = int(i);
      }
      correct &= f.pull_after_compute == (c > waited_compute ? c : -1);
      correct &= f.compute_after_writeback == (d > waited_copy ? d : -1);
      if (c > waited_compute) correct &= fences[size_t(c)].record_compute;
      waited_compute = std::max(c, waited_compute);
      waited_copy = std::max(d, waited_copy);
      for (Range p : step.release) {
        if (p.arena_offset == kNoArena) correct &= f.record_compute;
        else for (size_t j = 0; j < p.bytes; ++j) compute[p.arena_offset + j] = int(i);
      }
      for (Range p : step.write_back) {
        correct &= f.record_compute;
        waited_compute = int(i);
        if (p.arena_offset == kNoArena) std::fill(copy.begin(), copy.end(), int(i));
        else for (size_t j = 0; j < p.bytes; ++j) copy[p.arena_offset + j] = int(i);
      }
    }
  }
  check(correct, "compiled stream waits match the byte scoreboard across passes");
  paged::RangeReaders r;
  r.read(2, 4, 1);
  r.read(3, 2, 2);
  check(r.before_write(1, 1) == -1 && r.before_write(6, 1) == -1 && r.before_write(2, 1) == 1 &&
            r.before_write(5, 1) == 1 && r.before_write(2, 4) == 2, "partial reuse preserves both endpoints");
  bool rejected = false;
  try {
    r.read(kNoArena - 1, 2, 3);
  } catch (const std::out_of_range&) {
    rejected = true;
  }
  check(rejected, "wrapped arena range refused");
}

}  // namespace

int main() {
  check_pass_fences();
  fuzz_tail(6000);
  fuzz_indexes(3000);
  fuzz_release_pull(6000);
  bench_tail(0.0);
  bench_tail(0.3);
  bench_release_pull();
  return flyx::test::finish("span_overlap_test");
}
