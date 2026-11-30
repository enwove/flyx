// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <span>
#include <vector>

namespace flyx::cuda {

// The share of a layer's rows with at least one of their `top_k` routes on a host expert, each route on one as often as
// `host_routes` of `routes`: what gathering a round's host experts pays for (ExpertAddressSpace::select_gather).
inline double host_row_share(double routes, double host_routes, int top_k) {
  if (routes <= 0 || top_k <= 0) return 0;
  return 1 - std::pow(1 - std::clamp(host_routes / routes, 0.0, 1.0), top_k);
}
// A layer's multirow rounds gather its host experts from this share of its rows with one.
constexpr double kGatherRowShare = 0.2;

struct ExpertOrder {
  explicit ExpertOrder(size_t n) : slot(n), id(n), scores(n), counts(n) {
    std::iota(slot.begin(), slot.end(), 0);
    id = slot;
  }
  std::vector<int> slot, id;
  std::vector<uint64_t> scores;
  std::vector<uint32_t> counts;

  // At a prompt boundary, credit the long-term distribution with a quarter of the observed slots.
  // Load and multi-session placement leave lifetime counts in scores. Start fresh when such a seed is used.
  bool observe_prompt(std::span<const uint32_t> decode, std::span<const uint64_t> heat, bool lifetime_scores) {
    const uint64_t live = std::accumulate(counts.begin(), counts.end(), uint64_t{0}) +
                          std::accumulate(decode.begin(), decode.end(), uint64_t{0});
    if (!live && lifetime_scores) return false;
    const double total = std::accumulate(heat.begin(), heat.end(), 0.0);
    const double scale = total ? double(live) / (4 * total) : 0.0;
    for (size_t i = 0; i < scores.size(); ++i) {
      const uint64_t carry = lifetime_scores ? 0 : scores[i] / 2;
      scores[i] = carry + counts[i] + decode[i] + uint64_t(scale * heat[i]);
    }
    return live != 0;
  }

  void observe() {
    for (size_t i = 0; i < scores.size(); ++i) scores[i] = scores[i] / 2 + counts[i];
  }

  // Swaps are between whole sessions. Prefer the existing resident on ties and use logical ID to break other ties.
  template <class Exchange>
  size_t update(int hot, const uint64_t* score, Exchange exchange, bool all = false) {
    size_t swaps = 0;
    for (size_t limit = all ? id.size() : (id.size() + 7) / 8; swaps < limit; ++swaps) {
      auto less = [&](int a, int b) { return score[a] != score[b] ? score[a] < score[b] : a > b; };
      auto victim = std::min_element(id.begin(), id.begin() + hot, less);
      auto incoming = std::max_element(id.begin() + hot, id.end(), less);
      if (victim == id.begin() + hot || incoming == id.end() || score[*incoming] <= score[*victim]) break;
      exchange(slot[*victim], slot[*incoming]);
      std::swap(slot[*victim], slot[*incoming]);
      std::iter_swap(victim, incoming);
    }
    return swaps;
  }
};

}  // namespace flyx::cuda
