// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Tests for the streaming arena's packer alone (core/plan/arena_packer.h, core/plan/interval_fit.h), against small
// brute-force models of the same rules: a map of used bytes for the first fit and the interval set, a plain
// place-in-order loop for every packing order, with pinned blocks, a cap, and write-backs to keep apart from.
#include <algorithm>
#include <cstdint>
#include <random>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "core/plan/arena_packer.h"
#include "core/plan/interval_fit.h"
#include "tests/common/check.h"

using namespace flyx;
using flyx::test::check;
using plan::ArenaBlock;
using plan::ArenaPacker;
using plan::Interval;
using plan::PackOptions;
using plan::PackOrder;
using plan::Packing;
using plan::PinnedBlock;

namespace {

using Rng = std::mt19937;
int pick(Rng& rng, int lo, int hi) { return lo + int(rng() % uint32_t(hi - lo + 1)); }

// The lowest multiple of `align` where `size` bytes are free: 0, or right after some interval.
uint64_t slow_first_fit(const std::vector<Interval>& used, uint64_t size, uint64_t align) {
  if (size == 0) return 0;
  auto clear = [&](uint64_t at) {
    return std::none_of(used.begin(), used.end(), [&](const Interval& iv) {
      return at < iv.second && iv.first < at + size;
    });
  };
  if (clear(0)) return 0;
  uint64_t lowest = UINT64_MAX;
  for (const Interval& iv : used) {
    const uint64_t at = (iv.second + align - 1) / align * align;
    if (at < lowest && clear(at)) lowest = at;
  }
  return lowest;
}

std::vector<Interval> random_intervals(Rng& rng, int most) {
  std::vector<Interval> v(size_t(pick(rng, 0, most)));
  for (Interval& iv : v) {
    iv.first = uint64_t(pick(rng, 0, 300));
    iv.second = iv.first + uint64_t(pick(rng, 1, 40));
  }
  return v;
}

void test_first_fit_revisits_earlier_lists() {
  const Interval a[] = {{8, 15}, {24, 32}};
  const Interval b[] = {{16, 22}};
  const Interval c[] = {{0, 5}};
  const Interval* lists[] = {a, b, c};
  const size_t sizes[] = {2, 1, 1};
  size_t pos[3];
  check(plan::lowest_free_aligned_merged(lists, sizes, pos, 3, 8, 8) == 32,
        "the last list advances into gaps that earlier lists must check again");
}

void test_first_fit_matches_brute_force() {
  Rng rng(1);
  int wrong = 0;
  for (int round = 0; round < 4000; ++round) {
    const uint64_t size = uint64_t(pick(rng, 0, 50)), align = uint64_t(1) << pick(rng, 0, 5);
    std::vector<std::vector<Interval>> lists(size_t(pick(rng, 1, int(plan::kMaxMergedLists))));
    std::vector<Interval> all;
    for (auto& l : lists) {
      l = random_intervals(rng, 5);
      all.insert(all.end(), l.begin(), l.end());
      plan::merge_intervals(l);
    }
    const uint64_t want = slow_first_fit(all, size, align);
    std::vector<const Interval*> data;
    std::vector<size_t> sizes, pos(lists.size());
    for (const auto& l : lists) {
      data.push_back(l.data());
      sizes.push_back(l.size());
    }
    wrong += plan::lowest_free_aligned_merged(data.data(), sizes.data(), pos.data(), lists.size(), size, align) != want;
    std::vector<Interval> any_order = all;
    wrong += plan::lowest_free_aligned_offset(any_order, size, align) != want;
    if (lists.size() == 1) {
      wrong += plan::lowest_free_aligned_sorted(data[0], sizes[0], size, align) != want;
    } else if (lists.size() == 2) {
      wrong += plan::lowest_free_aligned_two_sorted(data[0], sizes[0], data[1], sizes[1], size, align) != want;
    } else if (lists.size() == 3) {
      wrong += plan::lowest_free_aligned_three_sorted(data[0], sizes[0], data[1], sizes[1], data[2], sizes[2], size,
                                                      align) != want;
    }
  }
  check(wrong == 0, "every first fit finds the lowest free aligned offset of the union of its lists");
}

// A set of bytes kept merged, however its pieces arrive: inside the inline four, past them, and back below.
void test_interval_set_stays_merged() {
  Rng rng(2);
  bool same = true;
  size_t most = 0;
  plan::IntervalSet set;
  for (int round = 0; round < 1500; ++round) {
    set.clear();
    std::vector<Interval> all;
    const int span = pick(rng, 0, 1) ? 40 : 6;
    for (int i = pick(rng, 1, 30); i > 0; --i) {
      const uint64_t lo = uint64_t(pick(rng, 0, 400)), hi = lo + uint64_t(pick(rng, 0, span));
      set.insert(lo, hi);
      if (lo < hi) all.push_back({lo, hi});
      std::vector<Interval> merged = all;
      plan::merge_intervals(merged);
      same = same && std::equal(merged.begin(), merged.end(), set.data(), set.data() + set.size());
      most = std::max(most, set.size());
    }
  }
  check(same, "an IntervalSet holds what sorting and merging every insert gives");
  check(most > 16, "the sets grew past the inline intervals and the linear search (" + std::to_string(most) + ")");
}

// ---- Packing

struct Case {
  int n_steps = 0;
  uint64_t align = 1;
  std::vector<ArenaBlock> blocks;
  std::vector<PinnedBlock> pinned;
};

Case random_case(Rng& rng, bool pins) {
  Case c;
  c.n_steps = pick(rng, 1, pick(rng, 0, 5) == 0 ? 160 : 12);
  c.align = uint64_t(1) << pick(rng, 0, 4);
  const int n = pick(rng, 0, 60) == 0 ? 300 : pick(rng, 0, 24);  // from 256 blocks the size order is radix-sorted
  uint64_t slot = 0;
  for (int i = 0; i < n; ++i) {
    ArenaBlock b;
    b.block_id = i;
    b.first_live_step = pick(rng, 0, c.n_steps - 1);
    const int longest = pick(rng, 0, 6) == 0 ? c.n_steps : 3;
    b.release_step = std::min(c.n_steps - 1, b.first_live_step + pick(rng, 0, longest));
    b.total_bytes = uint64_t(pick(rng, 0, 3) == 0 ? 32 : pick(rng, 1, 60));
    b.has_write_back = pick(rng, 0, 3) == 0;
    if (pins && pick(rng, 0, 4) == 0) {
      c.pinned.push_back({i, slot});
      slot += (b.total_bytes + c.align - 1) / c.align * c.align;
    }
    c.blocks.push_back(b);
  }
  return c;
}

// The packer's rules, one block after the other, each against every block placed before it.
Packing slow_pack(const Case& c, const PackOptions& o) {
  Packing out;
  out.offsets.assign(c.blocks.size(), 0);
  std::vector<uint8_t> is_pinned(c.blocks.size(), 0);
  std::vector<const ArenaBlock*> placed, order;
  auto bytes_of = [&](const ArenaBlock& b) {
    const uint64_t at = out.offsets[size_t(b.block_id)];
    return Interval{at, at + b.total_bytes};
  };
  for (const PinnedBlock& p : c.pinned) {
    is_pinned[size_t(p.block_id)] = 1;
    out.offsets[size_t(p.block_id)] = p.offset;
    placed.push_back(&c.blocks[size_t(p.block_id)]);
    out.end = std::max(out.end, bytes_of(*placed.back()).second);
    if (o.cap_end > 0 && out.end > o.cap_end) return out;
  }
  for (const ArenaBlock& b : c.blocks) {
    if (!is_pinned[size_t(b.block_id)]) order.push_back(&b);
  }
  auto rank = [&](const ArenaBlock& b) {
    const int64_t held = b.release_step - b.first_live_step, bytes = int64_t(b.total_bytes);
    const std::pair<int64_t, int64_t> by = o.order == PackOrder::size_first       ? std::pair{-bytes, -held}
                                           : o.order == PackOrder::duration_first ? std::pair{-held, -bytes}
                                                                : std::pair{-int64_t(b.release_step), -bytes};
    return std::tuple(by.first, by.second, b.first_live_step, b.block_id);
  };
  std::sort(order.begin(), order.end(), [&](const ArenaBlock* a, const ArenaBlock* b) { return rank(*a) < rank(*b); });
  for (const ArenaBlock* b : order) {
    if (o.cap_end > 0 && out.end > o.cap_end) return out;
    std::vector<Interval> beside, apart;
    for (const ArenaBlock* q : placed) {
      const int last = is_pinned[size_t(q->block_id)] ? c.n_steps - 1 : q->release_step;
      if (q->first_live_step <= b->release_step && b->first_live_step <= last) beside.push_back(bytes_of(*q));
      if ((b->has_write_back && q->first_live_step == b->release_step + 1) ||
          (!is_pinned[size_t(q->block_id)] && q->has_write_back && q->release_step == b->first_live_step - 1)) {
        apart.push_back(bytes_of(*q));
      }
    }
    uint64_t at = slow_first_fit(beside, b->total_bytes, c.align);
    if (o.avoid_write_backs && !apart.empty()) {
      apart.insert(apart.end(), beside.begin(), beside.end());
      const uint64_t clear = slow_first_fit(apart, b->total_bytes, c.align);
      if (clear + b->total_bytes <= o.cap_end) at = clear;
    }
    out.offsets[size_t(b->block_id)] = at;
    out.end = std::max(out.end, at + b->total_bytes);
    placed.push_back(b);
  }
  if (o.cap_end > 0 && out.end > o.cap_end) return out;
  for (const ArenaBlock& a : c.blocks) {
    for (const ArenaBlock& b : c.blocks) {
      if (!a.has_write_back || b.first_live_step != a.release_step + 1) continue;
      const Interval x = bytes_of(a), y = bytes_of(b);
      out.write_back_overlaps += x.first < y.second && y.first < x.second;
    }
  }
  return out;
}

void test_packing_matches_brute_force() {
  Rng rng(3);
  int wrong = 0, capped = 0, kept_apart = 0, overlaps = 0;
  for (int round = 0; round < 700; ++round) {
    const Case c = random_case(rng, round % 3 == 0);
    ArenaPacker packer(c.n_steps, c.align);
    for (PackOrder order : {PackOrder::size_first, PackOrder::duration_first, PackOrder::release_last_first}) {
      PackOptions o;
      o.order = order;
      o.offsets = o.count_write_back_overlaps = true;
      const Packing want = slow_pack(c, o), got = packer.pack(c.blocks, c.pinned, o);
      wrong += got.end != want.end || got.offsets != want.offsets ||
               got.write_back_overlaps != want.write_back_overlaps;
      overlaps += want.write_back_overlaps > 0;

      // The same packing where only its end is asked, and inside a cap it reaches.
      PackOptions end_only;
      end_only.order = order;
      end_only.cap_end = want.end;
      const Packing end = packer.pack(c.blocks, c.pinned, end_only);
      wrong += end.end != want.end || !end.offsets.empty();

      // Inside a tighter cap it stops, past the cap.
      if (want.end > 1) {
        end_only.cap_end = want.end - 1;
        const Packing over = packer.pack(c.blocks, c.pinned, end_only);
        wrong += over.end <= end_only.cap_end || over.end != slow_pack(c, end_only).end;
        ++capped;
      }

      // Room above the end lets write-backs be kept apart.
      o.avoid_write_backs = true;
      o.cap_end = want.end + uint64_t(pick(rng, 0, 80));
      const Packing want_apart = slow_pack(c, o), apart = packer.pack(c.blocks, c.pinned, o);
      wrong += apart.end != want_apart.end;
      if (apart.end <= o.cap_end) {
        wrong += apart.offsets != want_apart.offsets || apart.write_back_overlaps != want_apart.write_back_overlaps;
        kept_apart += apart.write_back_overlaps < want.write_back_overlaps;
      }
    }
  }
  check(wrong == 0, "every packing is the brute-force one (" + std::to_string(wrong) + " wrong)");
  check(capped > 1000 && overlaps > 300 && kept_apart > 100,
        "the cases stop at a cap (" + std::to_string(capped) + "), overlap write-backs (" + std::to_string(overlaps) +
            ") and keep some apart (" + std::to_string(kept_apart) + ")");
}

}  // namespace

int main() {
  test_first_fit_revisits_earlier_lists();
  test_first_fit_matches_brute_force();
  test_interval_set_stays_merged();
  test_packing_matches_brute_force();
  return flyx::test::finish("arena_packer_test");
}
