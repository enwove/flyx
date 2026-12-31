// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// First fit over byte intervals: the lowest aligned offset where a block of `size` bytes touches nothing that is
// already placed.  Header-only: the streaming arena's packer (arena_packer.h) runs it once a block, thousands of times
// a prompt's plan.
//
// For size > 0 the answer depends only on the union of the intervals: the scan skips every candidate overlapping one,
// and touching intervals [a, b) [b, c) leave no hole between them.  So a caller may merge them however it likes, and
// every function here gives the same answer for the same union; they differ in what order their input must be in.  No
// interval is empty, and `align` is a power of two.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

namespace flyx::plan {

using Interval = std::pair<uint64_t, uint64_t>;  // [begin, end) bytes

// The scan itself, over intervals in ascending begin.  An interval's place among others of the same begin never changes
// the answer: the candidate only grows, and each of them is checked against the same begin.
struct FirstFit {
  uint64_t size;
  uint64_t mask;  // align - 1
  uint64_t candidate = 0;

  FirstFit(uint64_t size_bytes, uint64_t align) : size(size_bytes), mask(align - 1) {}

  // Whether the block fits before `iv`; if not, the candidate moves past it.
  bool fits_before(const Interval& iv) {
    if (candidate + size <= iv.first) return true;
    if (iv.second > candidate) candidate = (iv.second + mask) & ~mask;
    return false;
  }
};

// Intervals in any order: sorts them.
inline uint64_t lowest_free_aligned_offset(std::vector<Interval>& occupied, uint64_t size, uint64_t align) {
  if (size == 0 || occupied.empty()) return 0;
  std::sort(occupied.begin(), occupied.end());
  FirstFit fit(size, align);
  for (const Interval& iv : occupied) {
    if (fit.fits_before(iv)) break;
  }
  return fit.candidate;
}

// One list sorted by begin.
inline uint64_t lowest_free_aligned_sorted(const Interval* occupied, size_t n, uint64_t size, uint64_t align) {
  if (size == 0) return 0;
  FirstFit fit(size, align);
  for (size_t i = 0; i < n; ++i) {
    if (fit.fits_before(occupied[i])) break;
  }
  return fit.candidate;
}

// Two lists, each sorted by begin.
inline uint64_t lowest_free_aligned_two_sorted(const Interval* a, size_t na, const Interval* b, size_t nb,
                                               uint64_t size, uint64_t align) {
  if (size == 0) return 0;
  FirstFit fit(size, align);
  size_t i = 0, j = 0;
  while (i < na && j < nb) {
    if (fit.fits_before(a[i].first <= b[j].first ? a[i++] : b[j++])) return fit.candidate;
  }
  while (i < na) {
    if (fit.fits_before(a[i++])) return fit.candidate;
  }
  while (j < nb) {
    if (fit.fits_before(b[j++])) return fit.candidate;
  }
  return fit.candidate;
}

// Three lists, each sorted by begin.
inline uint64_t lowest_free_aligned_three_sorted(const Interval* a, size_t na, const Interval* b, size_t nb,
                                                 const Interval* c, size_t nc, uint64_t size, uint64_t align) {
  if (size == 0) return 0;
  if (na == 0) return lowest_free_aligned_two_sorted(b, nb, c, nc, size, align);
  if (nb == 0) return lowest_free_aligned_two_sorted(a, na, c, nc, size, align);
  if (nc == 0) return lowest_free_aligned_two_sorted(a, na, b, nb, size, align);
  FirstFit fit(size, align);
  size_t i = 0, j = 0, k = 0;
  while (i < na || j < nb || k < nc) {
    const uint64_t fa = (i < na) ? a[i].first : UINT64_MAX;
    const uint64_t fb = (j < nb) ? b[j].first : UINT64_MAX;
    const uint64_t fc = (k < nc) ? c[k].first : UINT64_MAX;
    const Interval& iv = (fa <= fb && fa <= fc) ? a[i++] : (fb <= fc) ? b[j++] : c[k++];
    if (fit.fits_before(iv)) break;
  }
  return fit.candidate;
}

// Past this many lists, gathering and sorting them all (the first fit of a wide span visits nearly every interval)
// bounds the number of lists revisited whenever the candidate advances.
inline constexpr size_t kMaxMergedLists = 16;

// `k` <= kMaxMergedLists lists, each sorted by begin, without copying or sorting: stops at the first gap that fits.
// `pos` is scratch of `k` entries.
inline uint64_t lowest_free_aligned_merged(const Interval* const* lists, const size_t* sizes, size_t* pos, size_t k,
                                           uint64_t size, uint64_t align) {
  if (size == 0) return 0;
  std::fill(pos, pos + k, size_t(0));
  FirstFit fit(size, align);
  for (;;) {
    // Consume a list until the block fits before its next interval. A later list can advance the candidate
    // across that gap, so check the earliest unconsumed start before accepting it.
    uint64_t next = UINT64_MAX;
    for (size_t l = 0; l < k; ++l) {
      const Interval* list = lists[l];
      size_t i = pos[l];
      while (i < sizes[l] && !fit.fits_before(list[i])) ++i;
      pos[l] = i;
      if (i < sizes[l]) next = std::min(next, list[i].first);
    }
    if (fit.candidate + size <= next) return fit.candidate;
  }
}

// Sorts `v` and merges its overlapping and touching intervals in place.
inline void merge_intervals(std::vector<Interval>& v) {
  std::sort(v.begin(), v.end());
  size_t kept = 0;
  for (const Interval& iv : v) {
    if (kept > 0 && iv.first <= v[kept - 1].second) {
      v[kept - 1].second = std::max(v[kept - 1].second, iv.second);
    } else {
      v[kept++] = iv;
    }
  }
  v.resize(kept);
}

// A set of bytes as sorted, disjoint, non-touching intervals (v[i].second < v[i + 1].first).  What a step holds almost
// always merges to 1..4 of them, so four are stored inline and most steps never allocate.
class IntervalSet {
 public:
  size_t size() const { return on_heap() ? heap_.size() : size_t(inline_size_); }
  const Interval* data() const { return on_heap() ? heap_.data() : inline_; }
  void clear() {
    inline_size_ = 0;
    heap_.clear();
  }

  void insert(uint64_t lo, uint64_t hi) {
    if (lo >= hi) return;
    if (on_heap()) insert_on_heap(lo, hi);
    else insert_inline(lo, hi);
  }

 private:
  static constexpr size_t kInlineCap = 4;

  bool on_heap() const { return !heap_.empty(); }

  void spill_to_heap() {
    heap_.assign(inline_, inline_ + inline_size_);
    inline_size_ = 0;
  }

  void insert_inline(uint64_t lo, uint64_t hi) {
    if (inline_size_ == 0) {
      inline_[0] = {lo, hi};
      inline_size_ = 1;
      return;
    }
    Interval& last = inline_[inline_size_ - 1];
    if (lo == last.second) {
      last.second = hi;
      return;
    }
    if (lo > last.second) {
      if (inline_size_ < kInlineCap) {
        inline_[inline_size_++] = {lo, hi};
      } else {
        spill_to_heap();
        heap_.push_back({lo, hi});
      }
      return;
    }
    size_t i = 0;
    while (inline_[i].second < lo) ++i;
    if (hi < inline_[i].first) {
      if (inline_size_ < kInlineCap) {
        for (size_t k = inline_size_; k > i; --k) inline_[k] = inline_[k - 1];
        inline_[i] = {lo, hi};
        ++inline_size_;
      } else {
        spill_to_heap();
        heap_.insert(heap_.begin() + ptrdiff_t(i), {lo, hi});
      }
      return;
    }
    const size_t j = absorb(inline_, inline_size_, i, lo, hi);
    const size_t gone = j - (i + 1);
    if (gone > 0) {
      for (size_t k = j; k < inline_size_; ++k) inline_[k - gone] = inline_[k];
      inline_size_ -= uint32_t(gone);
    }
  }

  void insert_on_heap(uint64_t lo, uint64_t hi) {
    std::vector<Interval>& v = heap_;
    if (lo == v.back().second) {
      v.back().second = hi;
      return;
    }
    if (lo > v.back().second) {
      v.push_back({lo, hi});
      return;
    }
    size_t i = 0;
    if (v.size() <= 16) {
      while (v[i].second < lo) ++i;
    } else {
      i = size_t(std::lower_bound(v.begin(), v.end(), lo,
                                  [](const Interval& iv, uint64_t val) { return iv.second < val; }) -
                 v.begin());
    }
    if (hi < v[i].first) {
      v.insert(v.begin() + ptrdiff_t(i), {lo, hi});
      return;
    }
    const size_t j = absorb(v.data(), v.size(), i, lo, hi);
    if (j > i + 1) v.erase(v.begin() + ptrdiff_t(i + 1), v.begin() + ptrdiff_t(j));
  }

  // Widens v[i] to hold [lo, hi) and every later interval the widened one reaches; returns the first it does not.
  static size_t absorb(Interval* v, size_t n, size_t i, uint64_t lo, uint64_t hi) {
    const uint64_t new_lo = std::min(lo, v[i].first);
    uint64_t new_hi = std::max(hi, v[i].second);
    size_t j = i + 1;
    while (j < n && v[j].first <= new_hi) {
      new_hi = std::max(new_hi, v[j].second);
      ++j;
    }
    v[i] = {new_lo, new_hi};
    return j;
  }

  Interval inline_[kInlineCap];
  uint32_t inline_size_ = 0;
  std::vector<Interval> heap_;
};

}  // namespace flyx::plan
