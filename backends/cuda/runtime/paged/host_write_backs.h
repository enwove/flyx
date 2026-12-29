// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// How much pinned host memory a plan's write-backs take, step by step (pure C++, no CUDA).  Persistent objects take
// the whole granules their bytes touch, each once; scratch takes one range from the object's start to its last byte.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

namespace flyx::cuda::paged {

// Disjoint byte ranges [begin, end), sorted; ranges that touch are one.
using ByteRanges = std::vector<std::pair<size_t, size_t>>;

inline void add_range(ByteRanges* ranges, size_t begin, size_t end) {
  if (end <= begin) return;
  // The first range that touches the new one, and the first past it.
  auto first = std::lower_bound(ranges->begin(), ranges->end(), begin,
                                [](const std::pair<size_t, size_t>& r, size_t at) { return r.second < at; });
  auto last = first;
  for (; last != ranges->end() && last->first <= end; ++last) {
    begin = std::min(begin, last->first);
    end = std::max(end, last->second);
  }
  if (first == last) {
    ranges->insert(first, {begin, end});
    return;
  }
  *first = {begin, end};
  ranges->erase(first + 1, last);
}

class HostWriteBacks {
 public:
  explicit HostWriteBacks(size_t granule) : granule_(granule) {}

  // Object `tid`'s bytes [begin, end) are kept in pinned memory.
  void keep(int tid, size_t begin, size_t end) {
    if (end <= begin) return;
    Object& o = at(tid);
    const size_t last = (end + granule_ - 1) / granule_;
    if (o.granules.size() < last) o.granules.resize(last, 0);
    for (size_t g = begin / granule_; g < last; ++g) {
      if (o.granules[g]) continue;
      o.granules[g] = 1;
      o.bytes += granule_;
      live_ += granule_;
      kept_ += granule_;
    }
  }

  // Object `tid`'s scratch reaches `end`.
  void write_scratch(int tid, size_t end) {
    Object& o = at(tid);
    raise(&o.bytes, round_up(end, granule_), &live_);
    raise(&o.scratch, round_up(end, kScratchAlignment), &live_scratch_);
  }

  // The object's host memory is given back.
  void release(int tid) {
    if (size_t(tid) >= objects_.size()) return;  // it holds none
    Object& o = objects_[size_t(tid)];
    live_ -= o.bytes;
    live_scratch_ -= o.scratch;
    o = {};
  }

  // What is held now counts towards the peaks.
  void mark_peak() {
    peak_ = std::max(peak_, live_);
    scratch_peak_ = std::max(scratch_peak_, live_scratch_);
  }

  size_t peak() const { return peak_; }
  size_t scratch_peak() const { return scratch_peak_; }
  // Every granule kept, again where it was released in between.
  size_t kept_bytes() const { return kept_; }

 private:
  static constexpr size_t kScratchAlignment = 256;  // HostSpanPool's

  struct Object {
    size_t bytes = 0;
    size_t scratch = 0;
    std::vector<uint8_t> granules;  // a flag a granule kept
  };

  static size_t round_up(size_t bytes, size_t to) { return (bytes + to - 1) / to * to; }

  static void raise(size_t* held, size_t to, size_t* total) {
    if (to <= *held) return;
    *total += to - *held;
    *held = to;
  }

  Object& at(int tid) {
    if (size_t(tid) >= objects_.size()) objects_.resize(size_t(tid) + 1u);
    return objects_[size_t(tid)];
  }

  const size_t granule_;
  std::vector<Object> objects_;  // by table id
  size_t live_ = 0;
  size_t live_scratch_ = 0;
  size_t kept_ = 0;
  size_t peak_ = 0;
  size_t scratch_peak_ = 0;
};

}  // namespace flyx::cuda::paged
