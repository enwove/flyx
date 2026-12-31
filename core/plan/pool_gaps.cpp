// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/plan/pool_gaps.h"

#include <algorithm>
#include <functional>
#include <iterator>
#include <map>
#include <set>
#include <tuple>

namespace flyx::plan::pool {

using interfaces::ResourceManifest;

bool slots_disjoint(std::span<const PoolSlotLayout> slots) {
  for (size_t i = 1; i < slots.size(); ++i)
    if (slots[i - 1].offset + slots[i - 1].bytes > slots[i].offset) return false;
  return true;
}

std::vector<Gap> occupied_ranges(std::span<const PoolSlotLayout> slots) {
  std::vector<Gap> occ;
  occ.reserve(slots.size());
  for (const PoolSlotLayout& s : slots) occ.push_back({s.offset, s.offset + s.bytes});
  if (!std::is_sorted(occ.begin(), occ.end())) std::sort(occ.begin(), occ.end());
  std::vector<Gap> merged;
  merged.reserve(occ.size());
  for (const Gap& iv : occ) {
    if (!merged.empty() && iv.first <= merged.back().second) {
      merged.back().second = std::max(merged.back().second, iv.second);
    } else {
      merged.push_back(iv);
    }
  }
  return merged;
}

namespace {

template <typename Range, typename Bounds>
std::vector<Gap> free_gaps_of(const Range& occupied, uint64_t floor, uint64_t ceiling, uint64_t align,
                              Bounds bounds) {
  std::vector<Gap> gaps;
  uint64_t cursor = align_up(floor, align);
  for (const auto& item : occupied) {
    const auto [lo, hi] = bounds(item);
    if (hi <= cursor) continue;
    if (lo >= ceiling) break;
    if (lo > cursor) gaps.push_back({cursor, lo});
    cursor = align_up(hi, align);
    if (cursor >= ceiling) break;
  }
  if (cursor < ceiling) gaps.push_back({cursor, ceiling});
  return gaps;
}

}  // namespace

std::vector<Gap> free_gaps(const std::vector<Gap>& occupied, uint64_t floor, uint64_t ceiling, uint64_t align) {
  return free_gaps_of(occupied, floor, ceiling, align, [](const Gap& g) { return g; });
}

std::vector<Gap> free_gaps(std::span<const PoolSlotLayout> occupied, uint64_t floor, uint64_t ceiling, uint64_t align) {
  return free_gaps_of(occupied, floor, ceiling, align,
                      [](const PoolSlotLayout& s) { return Gap{s.offset, s.offset + s.bytes}; });
}

FirstFitGaps::FirstFitGaps(const std::vector<Gap>& sorted) {
  for (size_t i = 0; i < sorted.size(); i += kRun) {
    Run r;
    r.gaps.assign(sorted.begin() + ptrdiff_t(i), sorted.begin() + ptrdiff_t(std::min(sorted.size(), i + kRun)));
    refresh(r);
    runs_.push_back(std::move(r));
  }
}

bool FirstFitGaps::first_fit(uint64_t bytes, uint64_t* lo) const {
  for (const Run& r : runs_) {
    if (r.longest < bytes) continue;
    for (const Gap& g : r.gaps) {
      if (g.second - g.first >= bytes) {
        *lo = g.first;
        return true;
      }
    }
  }
  return false;
}

// Only the first gap met can keep a part below lo and only the last a part from hi up, so a run grows by one gap at
// most.
void FirstFitGaps::subtract(uint64_t lo, uint64_t hi) {
  if (lo >= hi) return;
  size_t ri = size_t(std::partition_point(runs_.begin(), runs_.end(),
                                          [&](const Run& r) { return r.gaps.back().second <= lo; }) -
                     runs_.begin());
  while (ri < runs_.size() && runs_[ri].gaps.front().first < hi) {
    std::vector<Gap>& gaps = runs_[ri].gaps;
    auto first = std::partition_point(gaps.begin(), gaps.end(), [&](const Gap& g) { return g.second <= lo; });
    auto last = first;
    Gap rest[2];
    size_t n = 0;
    for (; last != gaps.end() && last->first < hi; ++last) {
      if (last->first < lo) rest[n++] = {last->first, lo};
      if (hi < last->second) rest[n++] = {hi, last->second};
    }
    gaps.insert(gaps.erase(first, last), rest, rest + n);
    if (gaps.empty()) {
      runs_.erase(runs_.begin() + ptrdiff_t(ri));
      continue;
    }
    if (gaps.size() > 2 * kRun) {
      Run upper;
      upper.gaps.assign(gaps.begin() + ptrdiff_t(kRun), gaps.end());
      gaps.resize(kRun);
      refresh(upper);
      runs_.insert(runs_.begin() + ptrdiff_t(ri) + 1, std::move(upper));
    }
    refresh(runs_[ri]);
    ++ri;
  }
}


void FirstFitGaps::refresh(Run& r) {
  r.longest = 0;
  for (const Gap& g : r.gaps) r.longest = std::max(r.longest, g.second - g.first);
}

bool best_fit(const ResourceManifest& m, const std::vector<Gap>& gaps, std::vector<int> ids, uint64_t align,
              std::vector<PoolSlotLayout>* added, std::vector<int>* left) {
  if (!left) {
    // A placement takes at least its bytes out of one gap: an object longer than every gap, or more bytes than the
    // gaps hold, fails some placement.
    uint64_t longest = 0, room = 0, largest = 0, need = 0;
    for (const auto& [lo, hi] : gaps) {
      if (hi <= lo) continue;
      longest = std::max(longest, hi - lo);
      room = hi - lo > UINT64_MAX - room ? UINT64_MAX : room + (hi - lo);
    }
    for (int id : ids) {
      const uint64_t bytes = m.objects[size_t(id)].bytes;
      largest = std::max(largest, bytes);
      need = bytes > UINT64_MAX - need ? UINT64_MAX : need + bytes;
    }
    if (largest > longest || need > room) return false;
  }
  std::sort(ids.begin(), ids.end(), [&](int a, int b) {
    const uint64_t ba = m.objects[size_t(a)].bytes, bb = m.objects[size_t(b)].bytes;
    return ba != bb ? ba > bb : a < b;
  });
  std::set<std::tuple<uint64_t, uint64_t, uint64_t>> by_length;  // (hi - lo, lo, hi)
  for (const auto& [lo, hi] : gaps)
    if (hi > lo) by_length.insert({hi - lo, lo, hi});
  added->clear();
  if (left) {
    left->clear();
  } else {
    added->reserve(ids.size());
  }
  for (int id : ids) {
    const uint64_t bytes = m.objects[size_t(id)].bytes;
    const auto it = by_length.lower_bound({bytes, 0, 0});
    if (it == by_length.end()) {
      if (!left) return false;
      left->push_back(id);
      continue;
    }
    const auto [len, lo, hi] = *it;
    (void)len;
    by_length.erase(it);
    added->push_back({id, lo, bytes, false});
    const uint64_t next_lo = align_up(lo + bytes, align);
    if (next_lo < hi) by_length.insert({hi - next_lo, next_lo, hi});
  }
  return !left || left->empty();
}

void merge_by_offset(std::span<const PoolSlotLayout> kept, std::vector<PoolSlotLayout> added,
                     std::vector<PoolSlotLayout>* merged_out) {
  merged_out->clear();
  merged_out->reserve(kept.size() + added.size());
  // Placed offsets sit in gaps, apart from each other and from every kept offset: with kept offsets ascending and
  // distinct the merge is the one order a sort can give.
  bool distinct = true;
  for (size_t i = 1; i < kept.size() && distinct; ++i) distinct = kept[i - 1].offset < kept[i].offset;
  if (distinct) {
    std::sort(added.begin(), added.end(), slot_by_offset);
    std::merge(kept.begin(), kept.end(), added.begin(), added.end(), std::back_inserter(*merged_out), slot_by_offset);
  } else {
    merged_out->insert(merged_out->end(), kept.begin(), kept.end());
    merged_out->insert(merged_out->end(), added.begin(), added.end());
    std::sort(merged_out->begin(), merged_out->end(), slot_by_offset);
  }
}

bool best_fit_into(const ResourceManifest& m, std::span<const PoolSlotLayout> kept, const std::vector<Gap>& gaps,
                   const std::vector<int>& ids, uint64_t align, std::vector<PoolSlotLayout>* merged_out) {
  std::vector<PoolSlotLayout> added;
  if (!best_fit(m, gaps, ids, align, &added)) return false;
  merge_by_offset(kept, std::move(added), merged_out);
  return true;
}

void fill_gaps_by_size(const ResourceManifest& m, std::vector<Gap> gaps, const std::vector<int>& ids, uint64_t align,
                       std::vector<PoolSlotLayout>* added, std::vector<int>* left) {
  constexpr int kMaxNodes = 4096;
  constexpr uint64_t kMaxCount = 16;
  added->clear();
  left->clear();
  std::map<uint64_t, std::vector<int>, std::greater<uint64_t>> by_size;  // bytes -> ids, largest first
  for (int id : ids) by_size[m.objects[size_t(id)].bytes].push_back(id);
  for (auto& [bytes, v] : by_size) std::sort(v.begin(), v.end(), std::greater<int>());  // pop_back takes the lowest id
  std::stable_sort(gaps.begin(), gaps.end(),
                   [](const Gap& a, const Gap& b) { return a.second - a.first < b.second - b.first; });
  for (const auto& [lo, hi] : gaps) {
    if (by_size.empty()) break;
    const uint64_t cap = hi - lo;
    std::vector<std::pair<uint64_t, uint64_t>> sizes;  // (bytes, available), largest first
    for (const auto& [bytes, v] : by_size)
      if (!v.empty() && bytes <= cap) sizes.push_back({bytes, v.size()});
    if (sizes.empty()) continue;
    std::vector<uint64_t> take(sizes.size(), 0);
    if (cap / align_up(sizes.back().first, align) > kMaxCount) {
      uint64_t used = 0;  // aligned bytes taken so far (the next object starts there)
      for (size_t i = 0; i < sizes.size(); ++i) {
        const uint64_t a = align_up(sizes[i].first, align);
        while (take[i] < sizes[i].second && used + sizes[i].first <= cap) {
          ++take[i];
          used += a;
        }
      }
    } else {
      std::vector<uint64_t> cur(sizes.size(), 0);
      uint64_t best_used = 0;
      int nodes = 0;
      // `used`: the aligned bytes the objects taken so far span (each object's own bytes rounded up to `align`).
      auto dfs = [&](auto&& self, size_t k, uint64_t used) -> void {
        if (++nodes > kMaxNodes || best_used == cap) return;
        if (used > best_used) {
          best_used = used;
          take = cur;
        }
        if (k == sizes.size()) return;
        const uint64_t a = align_up(sizes[k].first, align);
        const uint64_t most = std::min<uint64_t>(sizes[k].second, used <= cap ? (cap - used) / a : 0);
        for (uint64_t c = most + 1; c-- > 0;) {
          cur[k] = c;
          self(self, k + 1, used + c * a);
          if (best_used == cap) break;
        }
        cur[k] = 0;
      };
      dfs(dfs, 0, 0);
    }
    uint64_t at = lo;
    for (size_t i = 0; i < sizes.size(); ++i) {
      std::vector<int>& v = by_size[sizes[i].first];
      for (uint64_t c = 0; c < take[i]; ++c) {
        added->push_back({v.back(), at, sizes[i].first, false});
        v.pop_back();
        at = align_up(at + sizes[i].first, align);
      }
      if (v.empty()) by_size.erase(sizes[i].first);
    }
  }
  for (const auto& [bytes, v] : by_size) left->insert(left->end(), v.rbegin(), v.rend());
}

namespace {

// The layout that keeps kept[0, k) (ascending offsets) where it is and lays out the rest again above it: the incoming
// objects first fill the holes among the kept prefix where they fit, then the slots past the prefix, in their order,
// and the incoming objects no hole held pack one after another from the prefix's aligned end, so a slot past the
// prefix that already sits where the packing puts it does not move.  False where they pass `ceiling`.  Nothing goes
// below `base` (aligned; every kept slot is at or above it).  k = 0 packs every object from `base`, which fits whenever
// their aligned bytes do.
bool keep_prefix_pack_rest(const ResourceManifest& m, const std::vector<PoolSlotLayout>& kept, size_t k,
                           const std::vector<int>& incoming, uint64_t align, uint64_t ceiling,
                           std::vector<PoolSlotLayout>* out, uint64_t base) {
  const uint64_t start = k > 0 ? align_up(kept[k - 1].offset + kept[k - 1].bytes, align) : base;
  if (start > ceiling) return false;
  std::vector<PoolSlotLayout> in_holes;
  std::vector<int> left;
  best_fit(m,
           start > base ? free_gaps(std::span<const PoolSlotLayout>(kept).first(k), base, start, align)
                        : std::vector<Gap>{},
           incoming, align, &in_holes, &left);
  std::vector<PoolSlotLayout> slots(kept.begin(), kept.begin() + std::ptrdiff_t(k));
  slots.reserve(kept.size() + incoming.size());
  uint64_t cursor = start;
  auto pack = [&](int id, uint64_t bytes) {
    const uint64_t offset = align_up(cursor, align);
    if (offset < cursor || offset > ceiling || bytes > ceiling - offset) return false;
    slots.push_back({id, offset, bytes, false});
    cursor = offset + bytes;
    return true;
  };
  for (size_t i = k; i < kept.size(); ++i)
    if (!pack(kept[i].object_id, kept[i].bytes)) return false;
  for (int id : left)
    if (!pack(id, m.objects[size_t(id)].bytes)) return false;
  merge_by_offset(slots, std::move(in_holes), out);
  return true;
}

}  // namespace

// The prefix is binary searched; only a k that was tried and fit is taken, so the result stays valid even where fitting
// is not monotone in k.
bool keep_longest_prefix_pack_rest(const ResourceManifest& m, const std::vector<PoolSlotLayout>& kept,
                                   const std::vector<int>& incoming, uint64_t align, uint64_t ceiling,
                                   std::vector<PoolSlotLayout>* best, uint64_t base) {
  if (!keep_prefix_pack_rest(m, kept, 0, incoming, align, ceiling, best, base)) return false;
  size_t lo = 0, hi = kept.size();
  while (lo < hi) {
    const size_t mid = lo + (hi - lo + 1) / 2;
    std::vector<PoolSlotLayout> trial;
    if (keep_prefix_pack_rest(m, kept, mid, incoming, align, ceiling, &trial, base)) {
      lo = mid;
      best->swap(trial);
    } else {
      hi = mid - 1;
    }
  }
  return true;
}

uint64_t stayed_bytes(const std::vector<PoolSlotLayout>& slots, const std::vector<const PoolSlotLayout*>& ref_slot) {
  if (ref_slot.empty()) return 0;
  uint64_t b = 0;
  for (const PoolSlotLayout& sl : slots)
    if (const PoolSlotLayout* r = ref_slot[size_t(sl.object_id)]; r && r->offset == sl.offset && r->bytes == sl.bytes)
      b += sl.bytes;
  return b;
}

FitBound::FitBound(const ResourceManifest& m, const std::vector<int>& ids, uint64_t align) : align_(align) {
  std::vector<uint64_t> bytes;
  for (int id : ids) {
    bytes.push_back(m.objects[size_t(id)].bytes);
    need_ = bytes.back() > UINT64_MAX - need_ ? UINT64_MAX : need_ + bytes.back();
  }
  std::sort(bytes.rbegin(), bytes.rend());
  for (size_t i = 0; i < bytes.size(); ++i) {
    if (i + 1 < bytes.size() && bytes[i + 1] == bytes[i]) continue;  // the last of a run: i + 1 objects this long
    if (sizes_.size() == kSizes) break;
    sizes_.push_back(bytes[i]);
    count_.push_back(i + 1);
  }
  room_for_.assign(sizes_.size(), 0);
}

}  // namespace flyx::plan::pool
