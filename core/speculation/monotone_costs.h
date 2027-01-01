// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#pragma once

namespace flyx {

// Pool adjacent violators: the least-squares nondecreasing prices of successive widths.
// A pool covers [first, last] in the input sequence. The caller owns one slot per input.
struct CostPool {
  double mean, weight;
  int first, last;
};

inline void append_cost(CostPool* pools, int& count, int index, double price, double weight) {
  CostPool next{price, weight, index, index};
  while (count && pools[count - 1].mean >= next.mean) {
    const auto& prev = pools[--count];
    next.weight += prev.weight;
    next.mean += (prev.mean - next.mean) * (prev.weight / next.weight);
    next.first = prev.first;
  }
  pools[count++] = next;
}

}  // namespace flyx
