// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Space: what a plan holds on each memory node at its peak, against what the node can give, and the short-prompt trim
// lower bound (how many of the coldest resident weights a prompt's scratch must displace, before any walk).
//
// Pure functions of their arguments: no search, no walk, no vendor API.
#pragma once

#include <cstdint>
#include <vector>

#include "core/plan/formula/topology.h"

namespace flyx::plan::formula {

// ---- per-node budgets ----

struct NodeUsage {
  NodeId node = 0;
  uint64_t peak_bytes = 0;  // the most the plan holds on the node at any one moment
};

struct NodeHeadroom {
  NodeId node = 0;
  uint64_t usable_bytes = 0;  // HardwareTopology::usable_bytes
  uint64_t peak_bytes = 0;    // summed over the usages naming the node
  int64_t headroom_bytes = 0;  // usable - peak (negative: short by that much)
};

struct SpaceCheckResult {
  bool fits = true;
  int first_deficit_node = -1;  // the first node (in usage order) whose peak passes its usable bytes, -1 when none
  uint64_t deficit_bytes = 0;   // how far that node is over
  std::vector<NodeHeadroom> nodes;  // one per node named, in first-named order
};

// Every node's summed peak against its usable bytes.  Several usages of one node add up (peaks the caller knows to be
// simultaneous); a node the topology does not list has 0 usable bytes.
SpaceCheckResult check_node_budgets(const HardwareTopology& topo, const std::vector<NodeUsage>& usage);

// ---- short-prompt trim lower bound (SOLVER_EXPLICIT section 6) ----
//
// A short prompt keeps the decode layout and makes room for its scratch by moving the coldest resident weights, in a
// fixed order, off the device.  For the first k of them moved, let
//   P(k)  the resident weights still packed in the pool (256-byte aligned, in their order): initial_pool_bytes less
//         the moved ones' aligned_pool_bytes,
//   A(k)  the transient arena the walk packs: at least, at every step t, the bytes base_live_bytes[t] says are live
//         there before any move, plus every moved weight that becomes streamed over the steps it must be on the
//         device ([interval_begin, interval_end]); a weight read in place from host memory adds nothing,
//   O     the device bytes outside the pool (unchanged by the moves),
//   G     the pool's mapping granule.
// Then the device holds at least
//   H_min(k) = O + G * ceil((P(k) + A_min(k)) / G),   A_min(k) = max_t (L_t + sum_{j<k, streamed} b_j [t in I_j]),
// and no k with H_min(k) above the budget can fit.  The first k whose H_min fits is the least any packing can need,
// so a walk there that fits is the minimal trim in that order.

struct TrimCandidate {
  uint64_t resident_bytes = 0;      // b_j: what the weight adds to the arena while streamed
  uint64_t aligned_pool_bytes = 0;  // what moving it takes out of the pool
  bool becomes_streamed = false;    // streamed (true) or read in place from host memory (false)
  int interval_begin = 0;           // the steps it is surely on the device when streamed (inclusive)
  int interval_end = -1;            // (an empty interval adds nothing)
};

struct TrimBoundResult {
  int min_k = -1;               // the first k in [0, trim_order.size()] with H_min(k) <= budget, -1 when none
  uint64_t min_peak_bytes = 0;  // H_min(min_k), or H_min of the whole order when none fits
  bool feasible = false;        // some k fits the bound
};

// O(K * span + steps).  base_live_bytes: L_t per step; candidate intervals are clipped to it.  A zero granule rounds
// nothing.  A budget of 0 is no limit (k = 0 fits).
TrimBoundResult trim_lower_bound_k(uint64_t device_budget, uint64_t fixed_outside_bytes, uint64_t granule_bytes,
                                   uint64_t initial_pool_bytes, const std::vector<uint64_t>& base_live_bytes,
                                   const std::vector<TrimCandidate>& trim_order);

// H_min(k) for every k in [0, trim_order.size()] (the curve trim_lower_bound_k searches).
std::vector<uint64_t> trim_lower_bound_curve(uint64_t fixed_outside_bytes, uint64_t granule_bytes,
                                             uint64_t initial_pool_bytes, const std::vector<uint64_t>& base_live_bytes,
                                             const std::vector<TrimCandidate>& trim_order);

}  // namespace flyx::plan::formula
