// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The host span pool (backends/cuda/runtime/paged/host_span_pool.h) over a mock backing that records which chunks are
// mapped: 256-byte spans, coalescing, persistent spans low and transient spans high, growth bounded by the budget, a
// failed batch (over budget, a refused map, a throwing map) leaving no span and no chunk behind, trim_to giving back
// only empty top chunks, and the telemetry.  No GPU.
#include "backends/cuda/runtime/paged/host_span_pool.h"

#include <cstddef>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#include "tests/common/check.h"

using flyx::test::check;
namespace paged = flyx::cuda::paged;
using paged::HostSpan;
using paged::HostSpanLifetime;
using paged::HostSpanPool;
using paged::HostSpanRequest;
using paged::HostSpanStatus;

namespace {

constexpr size_t KiB = size_t(1) << 10;
constexpr size_t MiB = size_t(1) << 20;
constexpr size_t kGranule = 2 * MiB;

struct MockBacking {
  std::set<size_t> mapped;  // chunk offsets
  int maps = 0;
  int unmaps = 0;
  int refuse_after = -1;  // map calls allowed before one returns false (-1: never)
  int throw_after = -1;   // map calls allowed before one throws
  bool bad_call = false;  // a call the pool should never make

  paged::HostSpanBacking backing(size_t capacity, size_t budget) {
    paged::HostSpanBacking b;
    b.granule_bytes = kGranule;
    b.va_capacity_bytes = capacity;
    b.budget_bytes = budget;
    b.map_chunk = [this](size_t offset, size_t bytes) {
      if (bytes != kGranule || offset % kGranule != 0 || mapped.count(offset)) bad_call = true;
      if (throw_after == 0) {
        throw_after = -1;
        throw std::runtime_error("mock map threw");
      }
      if (throw_after > 0) --throw_after;
      if (refuse_after == 0) {
        refuse_after = -1;
        return false;
      }
      if (refuse_after > 0) --refuse_after;
      ++maps;
      mapped.insert(offset);
      return true;
    };
    b.unmap_chunk = [this](size_t offset, size_t bytes) {
      if (bytes != kGranule || !mapped.count(offset)) bad_call = true;
      ++unmaps;
      mapped.erase(offset);
    };
    return b;
  }
  // The mapped chunks form the prefix [0, bytes).
  bool prefix(size_t bytes) const {
    if (mapped.size() * kGranule != bytes) return false;
    size_t at = 0;
    for (size_t o : mapped) {
      if (o != at) return false;
      at += kGranule;
    }
    return true;
  }
};

// A batch of one: the span, or an invalid one (and *status) where it cannot be had.
HostSpan take(HostSpanPool& pool, size_t bytes, uint32_t tag = 0,
              HostSpanLifetime lifetime = HostSpanLifetime::persistent, HostSpanStatus* status = nullptr) {
  const std::vector<HostSpan> spans = pool.alloc_batch({HostSpanRequest{bytes, lifetime, tag}}, status);
  return spans.empty() ? HostSpan{} : spans.front();
}

void test_basic_alignment_and_coalescing() {
  MockBacking m;
  {
    HostSpanPool pool(m.backing(64 * MiB, 64 * MiB));
    check(pool.mapped_bytes() == 0 && m.mapped.empty(), "a new pool maps nothing");
    HostSpanStatus st = HostSpanStatus::over_budget;
    const HostSpan a = take(pool, 1, 7, HostSpanLifetime::persistent, &st);
    check(st == HostSpanStatus::ok && a.valid(), "a 1-byte span");
    check(a.offset == 0 && a.bytes == 256 && a.requested == 1 && a.tag == 7, "it takes 256 bytes at offset 0");
    check(pool.mapped_bytes() == kGranule && m.prefix(kGranule), "one chunk mapped for it");
    const HostSpan b = take(pool, 300);
    const HostSpan c = take(pool, 256);
    const HostSpan d = take(pool, 1000);
    check(b.offset == 256 && b.bytes == 512, "the next span right after, 256-aligned");
    check(c.offset == 768 && d.offset == 1024 && d.bytes == 1024, "first fit packs persistent spans low");
    check(pool.check_invariants(), "invariants after four spans");

    check(pool.free(b) && pool.free(c), "free two neighbours");
    auto s = pool.stats();
    check(s.free_spans == 2, "the two freed neighbours coalesce into one hole (plus the top)");
    check(take(pool, 768).offset == 256, "the coalesced 768-byte hole is reused exactly");
    check(!pool.free(b), "a span freed twice is refused");
    HostSpan forged = a;
    forged.bytes = 512;
    check(!pool.free(forged), "a span whose size does not match is refused");
    check(!pool.free(HostSpan{}), "an invalid span is refused");
    check(take(pool, 0, 0, HostSpanLifetime::persistent, &st).valid() == false && st == HostSpanStatus::invalid_request,
          "zero bytes is an invalid request");
    check(pool.check_invariants(), "invariants after frees");
    check(!m.bad_call, "every backing call well-formed");
  }
  check(m.mapped.empty(), "the destructor unmaps every chunk");
}

void test_fragmentation_telemetry() {
  MockBacking m;
  HostSpanPool pool(m.backing(64 * MiB, 64 * MiB));
  std::vector<HostSpan> spans;
  for (int i = 0; i < 16; ++i) spans.push_back(take(pool, 64 * KiB));
  for (int i = 0; i < 16; i += 2) pool.free(spans[i]);  // every other one: 8 holes of 64 KiB
  auto s = pool.stats();
  check(s.live_spans == 8 && s.live_bytes == 8 * 64 * KiB, "8 live spans");
  check(s.free_bytes == kGranule - 8 * 64 * KiB, "free = mapped - live");
  check(s.free_spans == 9, "8 holes plus the top free span");
  check(s.largest_free_bytes == kGranule - 16 * 64 * KiB, "the largest free span is the top");
  check(s.fragmentation > 0.0 && s.fragmentation < 1.0, "fragmentation is between 0 and 1");
  check(s.high_watermark_live_bytes == 16 * 64 * KiB, "the live high watermark is the peak");
  check(s.trimmable_bytes == 0, "no whole empty chunk at the top");
  // A span larger than any hole skips them.
  const HostSpan big = take(pool, 128 * KiB);
  check(big.offset == 16 * 64 * KiB, "a span that fits no hole goes above them");
  for (int i = 1; i < 16; i += 2) pool.free(spans[i]);
  pool.free(big);
  s = pool.stats();
  check(s.free_spans == 1 && s.fragmentation == 0.0, "all freed: one free span, no fragmentation");
  check(s.trimmable_bytes == kGranule, "the whole chunk is trimmable");
  check(pool.check_invariants(), "invariants");
}

void test_growth_and_budget() {
  MockBacking m;
  HostSpanPool pool(m.backing(64 * MiB, 9 * MiB));  // budget rounds down to 8 MiB
  check(pool.budget_bytes() == 8 * MiB, "the budget rounds down to a granule");
  const HostSpan a = take(pool, 3 * MiB);
  check(a.valid() && pool.mapped_bytes() == 4 * MiB && m.maps == 2, "3 MiB maps two chunks");
  const HostSpan b = take(pool, 1 * MiB);
  check(b.offset == 3 * MiB && pool.mapped_bytes() == 4 * MiB, "1 MiB fits the top free span without growing");
  const HostSpan c = take(pool, 3 * MiB);
  check(c.offset == 4 * MiB && pool.mapped_bytes() == 8 * MiB, "the next span grows the top to the budget");
  HostSpanStatus st = HostSpanStatus::ok;
  check(!take(pool, 2 * MiB, 0, HostSpanLifetime::persistent, &st).valid() && st == HostSpanStatus::over_budget,
        "past the budget is refused");
  check(pool.mapped_bytes() == 8 * MiB && m.prefix(8 * MiB), "a refusal maps nothing");
  check(pool.stats().failed_allocs == 1, "the refusal is counted");
  // The free tail (1 MiB) is used before growing: a span straddling the tail and new chunks.
  check(pool.trim_to(16 * MiB).unmapped_bytes == 0, "raising the budget unmaps nothing");
  const HostSpan d = take(pool, 2 * MiB);
  check(d.offset == 7 * MiB && pool.mapped_bytes() == 10 * MiB && m.prefix(10 * MiB),
        "a span starts in the top free bytes and grows only the missing chunk");
  check(!take(pool, 64 * MiB, 0, HostSpanLifetime::persistent, &st).valid() && st == HostSpanStatus::over_capacity,
        "a span past the reservation is over capacity");
  check(pool.check_invariants() && !m.bad_call, "invariants");
}

void test_batch_rollback() {
  MockBacking m;
  HostSpanPool pool(m.backing(64 * MiB, 8 * MiB));
  const HostSpan keep = take(pool, 1 * MiB);
  const HostSpan hole = take(pool, 256 * KiB);
  const HostSpan keep2 = take(pool, 256 * KiB);
  pool.free(hole);  // a hole a batch span will take
  const auto before = pool.stats();
  const std::set<size_t> mapped_before = m.mapped;

  // Over budget on the third request: the first two (one in the hole, one growing the pool) are undone.
  HostSpanStatus st = HostSpanStatus::ok;
  auto spans = pool.alloc_batch({{200 * KiB, HostSpanLifetime::persistent, 1},
                                 {3 * MiB, HostSpanLifetime::persistent, 2},
                                 {8 * MiB, HostSpanLifetime::persistent, 3}},
                                &st);
  auto after = pool.stats();
  check(spans.empty() && st == HostSpanStatus::over_budget, "a batch over budget fails whole");
  check(after.live_spans == before.live_spans && after.live_bytes == before.live_bytes, "no span of it stays live");
  check(after.mapped_bytes == before.mapped_bytes && m.mapped == mapped_before, "the chunks it mapped are unmapped");
  check(after.free_spans == before.free_spans && after.largest_free_bytes == before.largest_free_bytes,
        "the free list is as before");
  check(after.high_watermark_live_bytes == before.high_watermark_live_bytes, "the live high watermark is restored");
  check(pool.check_invariants(), "invariants after an over-budget batch");

  // A refused map in the middle of growing.
  m.refuse_after = 1;  // the first chunk maps, the second is refused
  spans = pool.alloc_batch({{100 * KiB, HostSpanLifetime::transient, 1}, {4 * MiB, HostSpanLifetime::persistent, 2}},
                           &st);
  after = pool.stats();
  check(spans.empty() && st == HostSpanStatus::map_failed, "a refused map fails the batch");
  check(m.mapped == mapped_before && after.mapped_bytes == before.mapped_bytes, "the chunk it did map is unmapped");
  check(after.live_spans == before.live_spans && after.transient_live_spans == 0, "no span stays live");
  check(pool.check_invariants(), "invariants after a refused map");

  // A throwing map: the exception reaches the caller, after the same rollback.
  m.throw_after = 2;
  bool threw = false;
  try {
    pool.alloc_batch({{256 * KiB, HostSpanLifetime::persistent, 1}, {5 * MiB, HostSpanLifetime::persistent, 2}});
  } catch (const std::runtime_error&) {
    threw = true;
  }
  after = pool.stats();
  check(threw, "a throwing map rethrows");
  check(m.mapped == mapped_before && after.mapped_bytes == before.mapped_bytes, "chunks mapped before the throw undone");
  check(after.live_spans == before.live_spans && after.live_bytes == before.live_bytes, "no span leaked on a throw");
  check(pool.check_invariants(), "invariants after a throwing map");

  // The same batch then succeeds, in order, with the hole reused.
  spans = pool.alloc_batch({{200 * KiB, HostSpanLifetime::persistent, 1}, {3 * MiB, HostSpanLifetime::persistent, 2}},
                           &st);
  check(st == HostSpanStatus::ok && spans.size() == 2, "a batch that fits succeeds");
  check(spans[0].offset == hole.offset && spans[1].tag == 2, "in the requests' order, the hole reused");
  check(pool.alloc_batch({}, &st).empty() && st == HostSpanStatus::invalid_request, "an empty batch is invalid");
  check(pool.free(keep) && pool.free(keep2), "earlier spans still live as they were given");
  check(pool.check_invariants() && !m.bad_call, "invariants");
}

void test_transient_and_persistent() {
  MockBacking m;
  HostSpanPool pool(m.backing(64 * MiB, 64 * MiB));
  const HostSpan p1 = take(pool, 1 * MiB, 1, HostSpanLifetime::persistent);
  const HostSpan t1 = take(pool, 256 * KiB, 2, HostSpanLifetime::transient);
  const HostSpan p2 = take(pool, 256 * KiB, 3, HostSpanLifetime::persistent);
  check(p1.offset == 0, "persistent from the bottom");
  check(t1.end() == pool.mapped_bytes(), "transient carved from the top");
  check(p2.offset == 1 * MiB, "the next persistent packs below the transient");
  const HostSpan t2 = take(pool, 3 * MiB, 4, HostSpanLifetime::transient);
  check(t2.end() == pool.mapped_bytes() && pool.mapped_bytes() == 6 * MiB, "a transient that grows sits at the top");
  auto s = pool.stats();
  check(s.transient_live_spans == 2 && s.transient_live_bytes == 256 * KiB + 3 * MiB, "transient telemetry");
  check(s.persistent_live_bytes == 1 * MiB + 256 * KiB, "persistent telemetry");
  check(pool.free_transients() == 2, "the step's scratch is freed at once");
  s = pool.stats();
  check(s.transient_live_spans == 0 && s.live_bytes == 1 * MiB + 256 * KiB, "only persistent spans stay");
  check(s.trimmable_bytes == 4 * MiB, "the top chunks the transients held are trimmable again");
  const auto trim = pool.trim_to(0);
  check(trim.unmapped_bytes == 4 * MiB && pool.mapped_bytes() == 2 * MiB, "trim gives back the transients' chunks");
  check(trim.over_budget, "a persistent span keeps its chunk mapped past a zero budget");
  check(pool.check_invariants() && m.prefix(2 * MiB), "invariants");
}

void test_trim_busy_vs_idle() {
  MockBacking m;
  HostSpanPool pool(m.backing(64 * MiB, 32 * MiB));
  const HostSpan low = take(pool, 2 * MiB);
  const HostSpan mid = take(pool, 6 * MiB);
  const HostSpan top = take(pool, 2 * MiB);  // chunk 4
  check(pool.mapped_bytes() == 10 * MiB, "five chunks mapped");
  pool.free(mid);
  // The top chunk is busy: nothing below it can go even though chunks 1-3 are empty.
  auto trim = pool.trim_to(2 * MiB);
  check(trim.unmapped_bytes == 0 && trim.over_budget && pool.mapped_bytes() == 10 * MiB,
        "a busy top chunk keeps the empty chunks below it mapped");
  HostSpanStatus st = HostSpanStatus::ok;
  check(!take(pool, 8 * MiB, 0, HostSpanLifetime::persistent, &st).valid() && st == HostSpanStatus::over_budget,
        "over the lowered budget nothing grows");
  const HostSpan reused = take(pool, 4 * MiB);
  check(reused.offset == 2 * MiB, "the mapped hole is still usable over budget");
  pool.free(reused);
  pool.free(top);
  trim = pool.trim_to(4 * MiB);
  check(trim.unmapped_bytes == 6 * MiB && pool.mapped_bytes() == 4 * MiB && !trim.over_budget,
        "the idle top chunks go down to the budget, not past it");
  check(m.prefix(4 * MiB), "the backing holds the same prefix");
  trim = pool.trim_to(0);
  check(trim.unmapped_bytes == 2 * MiB && pool.mapped_bytes() == 2 * MiB && trim.over_budget,
        "down to the last live chunk");
  pool.free(low);
  trim = pool.trim_to(0);
  check(trim.mapped_bytes == 0 && m.mapped.empty() && !trim.over_budget, "everything freed: everything unmapped");
  const auto s = pool.stats();
  check(s.map_calls == uint64_t(m.maps) && s.unmap_calls == uint64_t(m.unmaps), "call counts match the backing's");
  check(s.high_watermark_mapped_bytes == 10 * MiB, "the mapped high watermark");
  check(pool.check_invariants() && !m.bad_call, "invariants");
}

// Seeded random alloc/free/trim against the invariants and the backing.
void test_random() {
  MockBacking m;
  HostSpanPool pool(m.backing(128 * MiB, 48 * MiB));
  uint64_t x = 0x9e3779b97f4a7c15ull;
  auto rnd = [&]() {
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    return x;
  };
  std::vector<HostSpan> live;
  bool ok = true;
  for (int i = 0; i < 4000; ++i) {
    const uint64_t r = rnd() % 10;
    if (r < 5) {
      const size_t bytes = 1 + size_t(rnd() % (3 * MiB));
      const auto lifetime = rnd() % 2 ? HostSpanLifetime::transient : HostSpanLifetime::persistent;
      const HostSpan s = take(pool, bytes, 0, lifetime);
      if (s.valid()) live.push_back(s);
    } else if (r < 7 && !live.empty()) {
      std::vector<HostSpanRequest> batch;
      for (int k = 0; k < 3; ++k) batch.push_back({1 + size_t(rnd() % (8 * MiB)), HostSpanLifetime::persistent, 0});
      for (const HostSpan& s : pool.alloc_batch(batch)) live.push_back(s);
    } else if (r < 9 && !live.empty()) {
      const size_t k = size_t(rnd() % live.size());
      const bool freed = pool.free(live[k]);
      ok = ok && freed;
      live.erase(live.begin() + std::ptrdiff_t(k));
    } else {
      pool.trim_to(rnd() % 2 ? 48 * MiB : 16 * MiB);
    }
    ok = ok && pool.check_invariants() && m.prefix(pool.mapped_bytes());
  }
  size_t live_bytes = 0;
  for (const HostSpan& s : live) live_bytes += s.bytes;
  check(ok, "random alloc/free/trim keeps the invariants and the backing's prefix");
  check(pool.stats().live_bytes == live_bytes, "live bytes match the spans held");
  check(!m.bad_call, "every backing call well-formed");
}

}  // namespace

int main() {
  test_basic_alignment_and_coalescing();
  test_fragmentation_telemetry();
  test_growth_and_budget();
  test_batch_rollback();
  test_transient_and_persistent();
  test_trim_busy_vs_idle();
  test_random();
  return flyx::test::finish("host_span_pool_test");
}
