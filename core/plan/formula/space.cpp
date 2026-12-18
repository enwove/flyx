// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/plan/formula/space.h"

#include <algorithm>

namespace flyx::plan::formula {

SpaceCheckResult check_node_budgets(const HardwareTopology& topo, const std::vector<NodeUsage>& usage) {
  SpaceCheckResult r;
  for (const NodeUsage& u : usage) {
    auto it = std::find_if(r.nodes.begin(), r.nodes.end(), [&](const NodeHeadroom& h) { return h.node == u.node; });
    if (it == r.nodes.end()) {
      NodeHeadroom h;
      h.node = u.node;
      h.usable_bytes = topo.usable_bytes(u.node);
      r.nodes.push_back(h);
      it = r.nodes.end() - 1;
    }
    it->peak_bytes += u.peak_bytes;
  }
  for (NodeHeadroom& h : r.nodes) {
    h.headroom_bytes = int64_t(h.usable_bytes) - int64_t(h.peak_bytes);
    if (h.peak_bytes > h.usable_bytes && r.fits) {
      r.fits = false;
      r.first_deficit_node = int(h.node);
      r.deficit_bytes = h.peak_bytes - h.usable_bytes;
    }
  }
  return r;
}

namespace {

uint64_t round_up(uint64_t bytes, uint64_t granule) {
  if (granule == 0) return bytes;
  return (bytes / granule + (bytes % granule != 0)) * granule;
}

// Walks k = 0..K, calling at(k, H_min(k)); stops when it returns false.
template <class Visit>
void walk_curve(uint64_t outside, uint64_t granule, uint64_t pool, const std::vector<uint64_t>& base_live,
                const std::vector<TrimCandidate>& order, Visit&& at) {
  std::vector<uint64_t> live = base_live;
  uint64_t arena = 0;
  for (uint64_t v : live) arena = std::max(arena, v);
  const int steps = int(live.size());
  for (size_t k = 0;; ++k) {
    if (!at(k, outside + round_up(pool + arena, granule))) return;
    if (k == order.size()) return;
    const TrimCandidate& c = order[k];
    pool = pool > c.aligned_pool_bytes ? pool - c.aligned_pool_bytes : 0;
    if (c.becomes_streamed && c.resident_bytes > 0) {
      // Only the steps the weight now joins can raise the arena: A_min grows as the max over them.
      const int b = std::max(c.interval_begin, 0), e = std::min(c.interval_end, steps - 1);
      for (int t = b; t <= e; ++t) {
        live[size_t(t)] += c.resident_bytes;
        arena = std::max(arena, live[size_t(t)]);
      }
    }
  }
}

}  // namespace

TrimBoundResult trim_lower_bound_k(uint64_t device_budget, uint64_t fixed_outside_bytes, uint64_t granule_bytes,
                                   uint64_t initial_pool_bytes, const std::vector<uint64_t>& base_live_bytes,
                                   const std::vector<TrimCandidate>& trim_order) {
  TrimBoundResult r;
  walk_curve(fixed_outside_bytes, granule_bytes, initial_pool_bytes, base_live_bytes, trim_order,
             [&](size_t k, uint64_t h) {
               r.min_peak_bytes = h;
               if (device_budget == 0 || h <= device_budget) {
                 r.min_k = int(k);
                 r.feasible = true;
                 return false;
               }
               return true;
             });
  return r;
}

std::vector<uint64_t> trim_lower_bound_curve(uint64_t fixed_outside_bytes, uint64_t granule_bytes,
                                             uint64_t initial_pool_bytes, const std::vector<uint64_t>& base_live_bytes,
                                             const std::vector<TrimCandidate>& trim_order) {
  std::vector<uint64_t> curve;
  curve.reserve(trim_order.size() + 1);
  walk_curve(fixed_outside_bytes, granule_bytes, initial_pool_bytes, base_live_bytes, trim_order,
             [&](size_t, uint64_t h) {
               curve.push_back(h);
               return true;
             });
  return curve;
}

}  // namespace flyx::plan::formula
