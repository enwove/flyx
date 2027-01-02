// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Byte ranges [begin, end) in a list: an object's valid and dirty ranges, and what of a range is left once others are
// taken from it.
#pragma once

#include <algorithm>
#include <cstddef>
#include <utility>
#include <vector>

namespace flyx::cuda::paged {

using Intervals = std::vector<std::pair<size_t, size_t>>;

// [begin, end) into a list, which it leaves in order, touching ranges as one.
inline void add_interval(Intervals& list, size_t begin, size_t end) {
  if (end <= begin) return;
  list.push_back({begin, end});
  std::sort(list.begin(), list.end());
  size_t out = 0;
  for (size_t i = 0; i < list.size(); ++i) {
    if (out > 0 && list[i].first <= list[out - 1].second) {
      list[out - 1].second = std::max(list[out - 1].second, list[i].second);
    } else {
      list[out++] = list[i];
    }
  }
  list.resize(out);
}

// [begin, end) out of a list.
inline void subtract_interval(Intervals& list, size_t begin, size_t end) {
  if (end <= begin || list.empty()) return;
  Intervals next;
  next.reserve(list.size() + 1);
  for (const auto& iv : list) {
    if (iv.second <= begin || iv.first >= end) {
      next.push_back(iv);
    } else {
      if (iv.first < begin) next.push_back({iv.first, begin});
      if (iv.second > end) next.push_back({end, iv.second});
    }
  }
  list.swap(next);
}

// Whether one range of a list in order holds all of [begin, end), and whether any holds some of it.
inline bool contains_interval(const Intervals& list, size_t begin, size_t end) {
  if (end <= begin) return true;
  for (const auto& iv : list) {
    if (iv.first <= begin && iv.second >= end) return true;
    if (iv.first > begin) break;
  }
  return false;
}

inline bool overlaps_interval(const Intervals& list, size_t begin, size_t end) {
  if (end <= begin) return false;
  for (const auto& iv : list) {
    if (iv.first < end && iv.second > begin) return true;
    if (iv.first >= end) break;
  }
  return false;
}

}  // namespace flyx::cuda::paged
