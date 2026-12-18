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

// ---- the four tiers: usable capacities and the four hard inequalities ----
//
// Usable capacities, from one live memory report:
//   C_VRAM(dev)  = free - (max(R_override, R_base, R_WDDM_floor) + R_pad + B_pending_sessions)
//   C_Pinned     = min(pin_limit - R_pin, avail_ram - R_ram)
//   C_RAM_total  = avail_ram - R_ram
// every difference saturating at 0.  The three reserves of a device are one bound (their largest, never a sum), as
// core/plan/budget.h keeps them: an explicit --vram-reserve, the base reserve and the WDDM floor each keep the same bytes.
//
// The four inequalities a plan must hold:
//   1. per device:   round_G(resident + stream_arena) + fixed <= C_VRAM(dev)   (VMM: one granule-rounded pool; a device
//                    without VMM rounds each resident object on its own: objectwise_resident_bytes)
//   2. host pinned:  sum over every GPU's part of (pinned weights + pinned K/V + staging ring + transient leases)
//                    <= C_Pinned  (one host serves all GPUs, of any vendor)
//   3. host RAM:     Peak_Pinned + Private_Pageable <= C_RAM_total
//   4. separation:   clean, disk-backed bytes (a mapped model file, a disk store's standby pages) are never private:
//                    they add 0 to (3), whatever their size (the OS drops them instead of paging them out).

struct DeviceMemoryInputs {
  NodeId node = 0;
  uint64_t free_bytes = 0;              // free now (one live report)
  uint64_t reserve_override_bytes = 0;  // R_override: an explicit reserve (0: none)
  uint64_t reserve_base_bytes = 0;      // R_base: the platform's base reserve
  uint64_t wddm_floor_bytes = 0;        // R_WDDM_floor: the single-allocation floor on WDDM memory (0 elsewhere)
  uint64_t pad_bytes = 0;               // R_pad: steady headroom between a budget and the next allocation
  uint64_t pending_session_bytes = 0;   // B_pending_sessions: committed sessions not yet in free_bytes
};

struct HostMemoryInputs {
  uint64_t pin_limit_bytes = 0;    // what the OS lets the process pin
  uint64_t pin_reserve_bytes = 0;  // R_pin
  uint64_t avail_ram_bytes = 0;    // available physical RAM now
  uint64_t ram_reserve_bytes = 0;  // R_ram
};

struct UsableCapacities {
  std::vector<NodeId> device_nodes;
  std::vector<uint64_t> vram;  // C_VRAM, one per device_nodes entry
  uint64_t pinned = 0;         // C_Pinned
  uint64_t ram_total = 0;      // C_RAM_total

  // C_VRAM of `node` (0 for a device the report does not name).
  uint64_t vram_of(NodeId node) const;
};

inline uint64_t saturating_sub(uint64_t a, uint64_t b) { return a > b ? a - b : 0; }
inline uint64_t saturating_add(uint64_t a, uint64_t b) { return a + b < a ? UINT64_MAX : a + b; }

// C_VRAM of one device: free less the single reserve bound, the pad and the pending sessions.
uint64_t usable_vram(const DeviceMemoryInputs& in);

UsableCapacities compute_usable_capacities(const std::vector<DeviceMemoryInputs>& devices, const HostMemoryInputs& host);

// What a plan holds on one device at its peak.
struct DeviceSpaceDemand {
  NodeId node = 0;
  uint64_t resident_bytes = 0;      // pool-resident weights
  uint64_t fixed_bytes = 0;         // K/V, live ports and workspace at the plan's shape (their own allocations)
  uint64_t stream_arena_bytes = 0;  // the streamed weights' ring (prefetch depth + 1 visits), mapped in the pool
  uint64_t granule_bytes = 0;       // the device's mapping granule (0: byte-granular)
  bool supports_vmm = true;
  uint64_t objectwise_resident_bytes = 0;  // no VMM: the resident objects each rounded to the granule
};

// What one GPU's plan (or another model on the host) holds in host memory.
struct HostSpaceDemand {
  uint64_t pinned_weight_bytes = 0;     // weights resident in pinned host memory
  uint64_t pinned_kv_bytes = 0;         // K/V kept in pinned host memory
  uint64_t staging_ring_bytes = 0;      // the pageable -> pinned staging ring
  uint64_t transient_pin_bytes = 0;     // pin and prefetch leases live during the plan
  uint64_t private_pageable_bytes = 0;  // anonymous pageable copies (weights a host path rewrote, pageable K/V)
  uint64_t clean_backed_bytes = 0;      // file-backed or standby pages: reported, billed 0 (inequality 4)
};

struct DeviceSpaceResult {
  NodeId node = 0;
  uint64_t capacity_bytes = 0;  // C_VRAM
  uint64_t peak_bytes = 0;      // the left side of inequality 1
  uint64_t rounding_bytes = 0;  // what granule rounding adds
  int64_t headroom_bytes = 0;
};

struct FourTierResult {
  bool fits = true;
  int failed_inequality = 0;  // 1..3: the first inequality that fails (0: all hold)
  int failed_device = -1;     // inequality 1: the first device node short of room
  uint64_t deficit_bytes = 0;
  std::vector<DeviceSpaceResult> devices;
  uint64_t pinned_peak_bytes = 0, pinned_capacity_bytes = 0;
  uint64_t ram_peak_bytes = 0, ram_capacity_bytes = 0;
  uint64_t clean_backed_bytes = 0;  // summed, never billed
};

// The device's peak (the left side of inequality 1) and the bytes its granule rounding adds.
uint64_t device_peak_bytes(const DeviceSpaceDemand& d, uint64_t* rounding_bytes = nullptr);

// Inequalities 1-3 (4 by construction: clean_backed_bytes never enter a sum).  host_parts are summed: one entry per
// GPU's plan, per other model, per session tier, all on the one host.
FourTierResult check_four_tier_space(const UsableCapacities& caps, const std::vector<DeviceSpaceDemand>& devices,
                                     const std::vector<HostSpaceDemand>& host_parts);

}  // namespace flyx::plan::formula
