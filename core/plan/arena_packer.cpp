// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/plan/arena_packer.h"

#include <algorithm>
#include <utility>

namespace flyx::plan {
namespace {

// A block held at most this many steps past its first is merged into each step's own set; a longer one would touch too
// many of them and is kept apart.
constexpr int kShortSpanMax = 64;

// SortKey's fields.  k0 = ~total_bytes, so more bytes sort first.  k1, from its lowest bit: whether the block is
// written back (1 bit, carried, never compared: ids differ), its id (25), its first live step (19), and for size_first
// kStepMask - the steps held (19), so a longer hold sorts first.
constexpr uint32_t kStepMask = 0x7FFFFu;     // up to 524,287 steps
constexpr uint32_t kBlockMask = 0x1FFFFFFu;  // up to 33,554,431 blocks
constexpr int kBlockShift = 1, kFirstStepShift = 26, kHeldShift = 45;

uint64_t key_tail(const ArenaBlock& b) {
  return (uint64_t(uint32_t(b.first_live_step)) << kFirstStepShift) |
         (uint64_t(uint32_t(b.block_id)) << kBlockShift) | uint64_t(b.has_write_back ? 1u : 0u);
}
int first_step_of(uint64_t k1) { return int((k1 >> kFirstStepShift) & kStepMask); }
int block_of(uint64_t k1) { return int((k1 >> kBlockShift) & kBlockMask); }
bool written_back_of(uint64_t k1) { return (k1 & 1u) != 0u; }

template <class T>
void clear_each(std::vector<std::vector<T>>& lists, size_t n) {
  lists.resize(n);
  for (auto& v : lists) v.clear();
}

}  // namespace

Packing ArenaPacker::pack(const std::vector<ArenaBlock>& blocks, const std::vector<PinnedBlock>& pinned,
                          const PackOptions& options) {
  begin(blocks, options);
  if (!pin(pinned)) return std::move(packing_);
  const bool compact = n_steps_ <= int(kStepMask) + 1 && blocks.size() <= size_t(kBlockMask) + 1;
  const bool finished = compact && options.order == PackOrder::size_first           ? place_size_first()
                        : compact && options.order == PackOrder::release_last_first ? place_release_last_first()
                                                                                    : place_sorted();
  if (finished && options.count_write_back_overlaps) packing_.write_back_overlaps = count_overlaps();
  return std::move(packing_);
}

void ArenaPacker::begin(const std::vector<ArenaBlock>& blocks, const PackOptions& options) {
  const size_t steps = size_t(std::max(n_steps_, 0));
  blocks_ = &blocks;
  options_ = options;
  options_.offsets = options.offsets || options.avoid_write_backs || options.count_write_back_overlaps;
  packing_ = Packing{};
  if (options_.offsets) packing_.offsets.assign(blocks.size(), 0);

  is_pinned_.clear();
  step_occupied_.resize(steps);
  for (IntervalSet& s : step_occupied_) s.clear();
  long_placed_.clear();
  pinned_unions_.clear();
  pinned_union_at_.clear();
  track_starts_ = options.avoid_write_backs || options.count_write_back_overlaps;
  if (track_starts_) clear_each(starts_at_, steps);
  if (options.avoid_write_backs) clear_each(written_back_at_, steps);
}

// Pinned blocks hold their addresses through the last step, so no later step's pull, allocate or workspace overwrites
// them before the pass finishes.  Every other block is released by then, so a pinned block is live beside block b
// exactly when it is first live by b's release_step: b sees the union of those, merged once per step.
bool ArenaPacker::pin(const std::vector<PinnedBlock>& pinned) {
  if (pinned.empty()) return true;
  is_pinned_.assign(blocks_->size(), 0);
  clear_each(pinned_from_, step_occupied_.size());
  for (const PinnedBlock& p : pinned) {
    const ArenaBlock& blk = (*blocks_)[size_t(p.block_id)];
    const uint64_t end = p.offset + blk.total_bytes;
    is_pinned_[size_t(p.block_id)] = 1;
    if (options_.offsets) packing_.offsets[size_t(p.block_id)] = p.offset;
    packing_.end = std::max(packing_.end, end);
    if (over_cap()) return false;
    pinned_from_[size_t(blk.first_live_step)].push_back({p.offset, end});
    if (track_starts_) starts_at_[size_t(blk.first_live_step)].push_back(p.block_id);
  }
  pinned_union_at_.assign(step_occupied_.size(), -1);
  for (size_t s = 0; s < pinned_from_.size(); ++s) {
    const std::vector<Interval>& fresh = pinned_from_[s];
    if (!fresh.empty()) {
      std::vector<Interval> merged = pinned_unions_.empty() ? std::vector<Interval>{} : pinned_unions_.back();
      merged.insert(merged.end(), fresh.begin(), fresh.end());
      merge_intervals(merged);
      pinned_unions_.push_back(std::move(merged));
    }
    pinned_union_at_[s] = int(pinned_unions_.size()) - 1;
  }
  return true;
}

const std::vector<Interval>* ArenaPacker::pinned_beside(int release_step) const {
  if (pinned_union_at_.empty()) return nullptr;
  const int at = pinned_union_at_[size_t(release_step)];
  return at >= 0 ? &pinned_unions_[size_t(at)] : nullptr;
}

// Places one block at the lowest offset free over its steps.  False once the packing crosses the cap.
bool ArenaPacker::place(const Item& item) {
  const uint64_t off = first_fit(item);
  const uint64_t end = off + item.total_bytes;
  if (options_.offsets) packing_.offsets[size_t(item.block_id)] = off;
  packing_.end = std::max(packing_.end, end);
  if (over_cap()) return false;
  if (item.total_bytes > 0) {
    if (item.release_step - item.first_live_step <= kShortSpanMax) {
      for (int s = item.first_live_step; s <= item.release_step; ++s) step_occupied_[size_t(s)].insert(off, end);
    } else {
      const auto at = std::upper_bound(long_placed_.begin(), long_placed_.end(), off,
                                       [](uint64_t v, const PlacedSpan& p) { return v < p.bytes.first; });
      long_placed_.insert(at, PlacedSpan{item.first_live_step, item.release_step, {off, end}});
    }
  }
  if (track_starts_) {
    starts_at_[size_t(item.first_live_step)].push_back(item.block_id);
    if (options_.avoid_write_backs && item.has_write_back) {
      written_back_at_[size_t(item.release_step)].push_back(item.block_id);
    }
  }
  return true;
}

// The same answer three ways, each quickest where it is taken: over the one or two steps most blocks live, straight
// from their sets; over a few more, or beside long-lived blocks, a merge of the sorted lists; over many, or beside
// write-backs to avoid, gathered and sorted.
uint64_t ArenaPacker::first_fit(const Item& item) {
  const int first = item.first_live_step, last = item.release_step;
  const uint64_t bytes = item.total_bytes;
  const std::vector<Interval>* pin = pinned_beside(last);
  const bool beside_write_backs =
      options_.avoid_write_backs &&
      ((item.has_write_back && last + 1 < n_steps_ && !starts_at_[size_t(last + 1)].empty()) ||
       (first > 0 && !written_back_at_[size_t(first - 1)].empty()));

  if (!beside_write_backs && long_placed_.empty() && last - first <= 1) {
    const IntervalSet& a = step_occupied_[size_t(first)];
    if (first == last) {
      return pin ? lowest_free_aligned_two_sorted(pin->data(), pin->size(), a.data(), a.size(), bytes, align_)
                 : lowest_free_aligned_sorted(a.data(), a.size(), bytes, align_);
    }
    const IntervalSet& b = step_occupied_[size_t(last)];
    return pin ? lowest_free_aligned_three_sorted(pin->data(), pin->size(), a.data(), a.size(), b.data(), b.size(),
                                                  bytes, align_)
               : lowest_free_aligned_two_sorted(a.data(), a.size(), b.data(), b.size(), bytes, align_);
  }

  // The steps' sets, the pinned union and the long-lived blocks: steps + 2 lists.
  if (!beside_write_backs && size_t(last - first) + 3 <= kMaxMergedLists) {
    long_beside_.clear();
    for (const PlacedSpan& other : long_placed_) {
      if (other.first_live_step <= last && first <= other.release_step) long_beside_.push_back(other.bytes);
    }
    const Interval* lists[kMaxMergedLists];
    size_t sizes[kMaxMergedLists], pos[kMaxMergedLists], k = 0;
    auto add = [&](const Interval* list, size_t n) {
      if (n == 0) return;
      lists[k] = list;
      sizes[k++] = n;
    };
    if (pin) add(pin->data(), pin->size());
    add(long_beside_.data(), long_beside_.size());
    for (int s = first; s <= last; ++s) add(step_occupied_[size_t(s)].data(), step_occupied_[size_t(s)].size());
    return lowest_free_aligned_merged(lists, sizes, pos, k, bytes, align_);
  }

  occupied_.clear();
  if (pin) occupied_.assign(pin->begin(), pin->end());
  for (const PlacedSpan& other : long_placed_) {
    if (other.first_live_step <= last && first <= other.release_step) occupied_.push_back(other.bytes);
  }
  for (int s = first; s <= last; ++s) {
    const IntervalSet& held = step_occupied_[size_t(s)];
    occupied_.insert(occupied_.end(), held.data(), held.data() + held.size());
  }
  if (beside_write_backs) {
    gather_write_back_neighbours(item);
    const uint64_t apart = lowest_free_aligned_offset(occupied_or_written_, bytes, align_);
    if (apart + bytes <= options_.cap_end) return apart;
  }
  return lowest_free_aligned_offset(occupied_, bytes, align_);
}

// occupied_ and the bytes `item` should stay off as well: of what starts right after it is written back, and of what is
// written back right before it starts.  Neither is live beside it (one starts after its release, the other ends before
// its first step), and no block is both.
void ArenaPacker::gather_write_back_neighbours(const Item& item) {
  occupied_or_written_ = occupied_;
  auto add = [&](const std::vector<int>& ids) {
    for (int id : ids) {
      const uint64_t off = packing_.offsets[size_t(id)];
      occupied_or_written_.push_back({off, off + (*blocks_)[size_t(id)].total_bytes});
    }
  };
  if (item.has_write_back && item.release_step + 1 < n_steps_) add(starts_at_[size_t(item.release_step + 1)]);
  if (item.first_live_step > 0) add(written_back_at_[size_t(item.first_live_step - 1)]);
}

template <class Visit>
void ArenaPacker::for_each_unpinned(Visit visit) const {
  for (size_t i = 0; i < blocks_->size(); ++i) {
    if (is_pinned_.empty() || !is_pinned_[i]) visit((*blocks_)[i]);
  }
}

// keys_ in ascending (k0, k1); the sorted run is in keys_ or keys_tmp_, whichever the result points into.
const ArenaPacker::SortKey* ArenaPacker::sort_by_size() {
  const size_t n = keys_.size();
  if (n < 256) {
    std::sort(keys_.begin(), keys_.end(),
              [](const SortKey& a, const SortKey& b) { return a.k0 != b.k0 ? a.k0 < b.k0 : a.k1 < b.k1; });
    return keys_.data();
  }
  uint64_t differs = 0;
  for (const SortKey& key : keys_) differs |= key.k0 ^ keys_[0].k0;
  // Stable LSD radix sort on varying bytes of k0 (~total_bytes), then sort equal-k0 runs by k1 only if needed.
  keys_tmp_.resize(n);
  SortKey* sorted = keys_.data();
  SortKey* dst = keys_tmp_.data();
  for (int shift = 0; shift < 64; shift += 8) {
    if (((differs >> shift) & 0xFFu) == 0u) continue;
    uint32_t at[256] = {};
    for (size_t i = 0; i < n; ++i) ++at[(sorted[i].k0 >> shift) & 0xFFu];
    uint32_t sum = 0;
    for (uint32_t& a : at) sum += std::exchange(a, sum);
    for (size_t i = 0; i < n; ++i) dst[at[(sorted[i].k0 >> shift) & 0xFFu]++] = sorted[i];
    std::swap(sorted, dst);
  }
  for (size_t i = 0; i < n;) {
    size_t j = i + 1;
    bool in_order = true;
    for (; j < n && sorted[j].k0 == sorted[i].k0; ++j) in_order = in_order && sorted[j - 1].k1 <= sorted[j].k1;
    if (!in_order) {
      std::sort(sorted + i, sorted + j, [](const SortKey& a, const SortKey& b) { return a.k1 < b.k1; });
    }
    i = j;
  }
  return sorted;
}

bool ArenaPacker::place_size_first() {
  keys_.clear();
  keys_.reserve(blocks_->size());
  for_each_unpinned([&](const ArenaBlock& b) {
    const uint32_t held = uint32_t(b.release_step - b.first_live_step);
    keys_.push_back({~b.total_bytes, (uint64_t(kStepMask - held) << kHeldShift) | key_tail(b)});
  });
  const SortKey* sorted = sort_by_size();
  for (size_t i = 0; i < keys_.size(); ++i) {
    const auto [k0, k1] = sorted[i];
    const int first = first_step_of(k1);
    const int held = int(kStepMask - uint32_t(k1 >> kHeldShift));
    if (!place({~k0, first, first + held, block_of(k1), written_back_of(k1)})) return false;
  }
  return true;
}

bool ArenaPacker::place_release_last_first() {
  // Counting sort by release step, the last first, then each step's blocks by key.
  const size_t steps = step_occupied_.size();
  bucket_count_.assign(steps, 0);
  for_each_unpinned([&](const ArenaBlock& b) { ++bucket_count_[size_t(b.release_step)]; });
  bucket_at_.resize(steps);
  uint32_t total = 0;
  for (size_t s = steps; s-- > 0;) {
    bucket_at_[s] = total;
    total += bucket_count_[s];
  }
  keys_.resize(total);
  for_each_unpinned([&](const ArenaBlock& b) {
    keys_[bucket_at_[size_t(b.release_step)]++] = {~b.total_bytes, key_tail(b)};
  });
  auto first = keys_.begin();
  for (size_t s = steps; s-- > 0;) {
    const auto last = first + ptrdiff_t(bucket_count_[s]);
    std::sort(first, last,
              [](const SortKey& a, const SortKey& b) { return a.k0 != b.k0 ? a.k0 < b.k0 : a.k1 < b.k1; });
    for (; first != last; ++first) {
      const auto [k0, k1] = *first;
      if (!place({~k0, first_step_of(k1), int(s), block_of(k1), written_back_of(k1)})) return false;
    }
  }
  return true;
}

template <PackOrder order>
void ArenaPacker::sort_items() {
  std::sort(items_.begin(), items_.end(), [](const Item& a, const Item& b) {
    const int held_a = a.release_step - a.first_live_step;
    const int held_b = b.release_step - b.first_live_step;
    if constexpr (order == PackOrder::release_last_first) {
      if (a.release_step != b.release_step) return a.release_step > b.release_step;
    }
    if constexpr (order == PackOrder::duration_first) {
      if (held_a != held_b) return held_a > held_b;
    }
    if (a.total_bytes != b.total_bytes) return a.total_bytes > b.total_bytes;
    if constexpr (order == PackOrder::size_first) {
      if (held_a != held_b) return held_a > held_b;
    }
    if (a.first_live_step != b.first_live_step) return a.first_live_step < b.first_live_step;
    return a.block_id < b.block_id;
  });
}

// Any order, and any number of steps and blocks.
bool ArenaPacker::place_sorted() {
  items_.clear();
  items_.reserve(blocks_->size());
  for_each_unpinned([&](const ArenaBlock& b) {
    items_.push_back({b.total_bytes, b.first_live_step, b.release_step, b.block_id, b.has_write_back});
  });
  switch (options_.order) {
    case PackOrder::size_first: sort_items<PackOrder::size_first>(); break;
    case PackOrder::duration_first: sort_items<PackOrder::duration_first>(); break;
    case PackOrder::release_last_first: sort_items<PackOrder::release_last_first>(); break;
  }
  for (const Item& item : items_) {
    if (!place(item)) return false;
  }
  return true;
}

size_t ArenaPacker::count_overlaps() const {
  size_t overlaps = 0;
  auto bytes_of = [&](size_t id) {
    return Interval{packing_.offsets[id], packing_.offsets[id] + (*blocks_)[id].total_bytes};
  };
  for (size_t i = 0; i < blocks_->size(); ++i) {
    const int next = (*blocks_)[i].release_step + 1;
    if (!(*blocks_)[i].has_write_back || next >= n_steps_) continue;
    const Interval written = bytes_of(i);
    for (int id : starts_at_[size_t(next)]) {
      const Interval started = bytes_of(size_t(id));
      if (written.first < started.second && started.first < written.second) ++overlaps;
    }
  }
  return overlaps;
}

}  // namespace flyx::plan
